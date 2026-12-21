#!/usr/bin/env python3
"""M183 (LONG, lane A): a second round with the long training caps -- TRAINING driver (CP1 games: m183_cp1_eval.py; report: m183_report.py; averaging: m183_avg.py).

Brief claude/taisei-rsi-worker-brief-20261222.md, lane A 2 (supervisor Cycle 144).
H183: 36 more phases with the long caps, from the best policy alone (base X), make a policy that clears more than X.
BASE X is fixed by the brief's rule before any M183 decision and written in m183_base.json: SAFE-M-251 iff M180's CP1 is SUPPORTED and SAFE-M-251 v LATE-251 on the panel
has D >= 0, else LATE-251 (needs audit 38 to have counted M181).

THIN WRAPPER over the pinned M174 training driver (m174_second_round.py 5002a6a7..., never edited; through it M169's training child, M168, M165, M163, M149, M143 and the
recipe's phase process). The phase child is X's own:
  late251   M179's child  = M174's child + the read-only killer record (m179_late_caps.install_killers);
  safem251  M180's child  = M175's child (18 appended inputs, add_in) + the moving-laser hit times for S and the shield label (m180_moving_labels.install_hits 'new') +
            its late record.
What differs from X's own round is only WHERE it runs (`rebind183`): indices 252..287, parent = X's committed index-251 model + Adam, FIFO window 244..251 of X's chain
(digest-checked replay at X's caps, with X's rollout block), labels of 216..251 from X's chain, new rollout block 190000-190599, audit phases 255 / 259 / 260 (= X's + 36).
Caps S4 20,000, S5 30,000, S6 40,000 (S2, S3 10,000) as X. Schedule j mod 12, own moves, L_safe 1.0, skip layer trained, torch seeds: the recipe's.
ONE ADDITION, read-only: phases 276..287 also copy their phase-end weights to <chain dir>/avg/weights_phase<j>.pt (m183_avg.py); nothing reads them during the training.

STEP 0 (local, Intel, lineage 48600, two processes, <= 480,000 decisions):
  identity   the SAME child under X's own indices ('--round x'): window 208..215 of SAFE-215 digest-equal, then X's committed step-0 phase (index 216, S6 Easy at the
             40,000 cap, 25,088 decisions, standing smoke seeds) = every committed file, record and update statistic (wall times dropped);
  round      M183's own wiring: window 244..251 of X digest-equal, every window phase at its own cap; X's model + Adam loaded (sha pinned); one S3 Hard and one S6 Easy
             phase at index 252: all records hold, the S6 one passes frame 10,000, the saved weights = the phase-end model.
Modes: phase / restore (children), m183-checks --part identity | round, m183-train (runner), m183-cont (runner), audit, seed-scan.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
sys.path.insert(0, str(HERE))
PIN = {'m174_second_round.py': '5002a6a78358bd49b6d00d44ac52bf63a454c58e7c8d66252813175b33f04577',
       'm175_shield_inputs_train.py': 'dcd3888fb72a2d202634cec1ba84b266dfd1d76564f68ee3e36877b7e090630f',
       'm175_continue.py': '146a0425', 'm179_late_caps.py': 'f657cde7', 'm180_moving_labels.py': '7dc9a148'}
for _f, _h in PIN.items():
    if not hashlib.sha256((HERE / _f).read_bytes()).hexdigest().startswith(_h):
        raise SystemExit(f'M183: the pinned {_f} differs')
import m174_second_round as d74  # noqa: E402  (pinned)
import m183_avg as avg  # noqa: E402

m169, m168, m165, m163, m157, m149, m143 = d74.m169, d74.m168, d74.m165, d74.m163, d74.m157, d74.m149, d74.m143
_wj, read_gz, sha256 = d74._wj, d74.read_gz, d74.sha256
TASK_ID, EXPERIMENT, PREREG_MARK, CP1_MARK, AMEND_MARK = 'M183', 'E66longround', 'M183 preregistration', 'M183 CP1', 'M183 Amendment'
OUT_DIR = HERE / 'evidence' / 'm183_long_round_20261222'
BASE_FILE = HERE / 'm183_base.json'
RESULTS, PARENTS, SAFE, LINEAGE = d74.RESULTS, list(d74.PARENTS), d74.SAFE, d74.LINEAGE
START, LO, HI = 251, 252, 287
START_X, LO_X, HI_X = 215, 216, 251
PHASE, WINDOW = m143.PHASE_DECISIONS, 8 * m143.PHASE_DECISIONS                  # 25,088; 200,704
CAP10 = m143.CAP10
CAPS = {2: CAP10, 3: CAP10, 4: 20_000, 5: 30_000, 6: 40_000}
BLOCK183, WIDTH183 = {48500: 190000, 48600: 190200, 48700: 190400}, 200
LANE = (190000, 199999)
SCAN_BLOCKS = ((190000, 190599), (190600, 190619))
JOBS = {'checks': 'm183-step0-20261222', 'train': 'm183-train-20261222', 'seg2': 'm183-train-seg2-20261222'}
AUDIT = {p: j + 36 for p, j in d74.AUDIT174.items()}                            # 255, 259, 260
SMOKES = {'s3h': (3, 3), 's6e': (6, 1)}
CHECKS_STOP = {'identity': WINDOW + PHASE, 'round': WINDOW + 2 * PHASE}         # 225,792 + 250,880 = 476,672
BASES = {
    'late251': {'task': 'M179', 'jobs': ('m179-train-20261221',), 'cand': 'm179_safe_of_{p}', 'block': {48500: 189356, 48600: 189556, 48700: 189756}, 'width': 200,
                'lane': (180000, 189999), 'seg1_end': HI, 'smoke': HERE / 'evidence' / 'm179_late_caps_20261221' / 'checks' / 'train' / 'smoke' / 'm179_s6e_of_48600',
                'records': ('own', 'safe', 'skip', 'db', 'swept', 'killers179'), 'held': (48500,)},
    'safem251': {'task': 'M180', 'jobs': ('m180-train-seg2-20261221', 'm180-train-seg2-cont-20261222'), 'cand': 'm180_safe_of_{p}',
                 'block': {48500: 173288, 48600: 173488, 48700: 173688}, 'width': 200, 'lane': (170000, 179999), 'seg1_end': 269,
                 'smoke': HERE / 'evidence' / 'm180_moving_labels_20261221' / 'checks' / 'train' / 'smoke' / 'm180_new_s6e_of_48600',
                 'records': ('own', 'safe', 'skip', 'db', 'swept', 'inputs175', 'm180'), 'held': ()}}
ROUNDS = {'x': (START_X, LO_X, HI_X), 'm183': (START, LO, HI)}
_CFG = {'base': None, 'sha': None, 'round': 'm183', 'caps': None}
_ORIG = {'block': dict(d74._ORIG['block']), 'width': d74._ORIG['width'], 'labels_source': d74._ORIG['labels_source'], 'dbt_dir': d74._ORIG['dbt_dir'],
         'safe215_dir': d74.safe215_dir, 'prepare174': d74.prepare174, 'apply149': m149.apply149, 'wire163': m163.wire, 'SAFE215_SHA': dict(d74.SAFE215_SHA)}


# ------------------------------------------------------------------ the base
def base_rule(cp1_verdict, d_v_late, m181_counted):
    """Pure. The brief's rule. None: stop and wake the supervisor."""
    if cp1_verdict == 'SUPPORTED' and d_v_late >= 0:
        return 'safem251'
    return 'late251' if m181_counted else None


def configure(base, sha):
    if base not in BASES or sorted(sha) != sorted(PARENTS):
        raise SystemExit(f'M183: unknown base {base}')
    _CFG.update(base=base, sha={int(p): h for p, h in sha.items()})


if BASE_FILE.exists():
    _b = json.loads(BASE_FILE.read_text())
    configure(_b['base'], {int(p): h for p, h in _b['model_sha256'].items()})


def X():
    if _CFG['base'] is None:
        raise SystemExit('M183: the base is not fixed yet (m183_base.json)')
    return BASES[_CFG['base']]


def x_dir(p, results=RESULTS):
    """X's committed chain 216..251 (the last job that holds its index-251 model)."""
    b = X()
    ds = [pathlib.Path(results) / j / f'train-{SAFE}-{p}' / b['cand'].format(p=p) for j in b['jobs']]
    return next((d for d in reversed(ds) if (d / f'cp1_model_phase{HI_X}.pt').exists()), ds[0])


def cand(p, arm=SAFE):
    if arm != SAFE:
        raise ValueError(arm)
    return f'm183_{arm}_of_{p}'


def chain_dir(p, results=RESULTS):
    return pathlib.Path(results) / JOBS['train'] / f'train-{SAFE}-{p}' / cand(p)


def seg_stop(k=START, end=None):
    """Decisions one job may charge: window + the phases k+1..end + 128."""
    return 128 + WINDOW + ((end or X()['seg1_end']) - k) * PHASE


# ------------------------------------------------------------------ pure rules (tested)
def block_ok(blocks, width, lane=LANE, forbidden=((42152, 42167), (43000, 43099), (190600, 190619))):
    """Pure. Per-lineage blocks inside the lane's range, pairwise disjoint, outside every forbidden range."""
    rs = sorted((b, b + width - 1) for b in blocks.values())
    return bool(all(lane[0] <= lo and hi <= lane[1] for lo, hi in rs) and all(a[1] < b[0] for a, b in zip(rs, rs[1:]))
                and all(hi < f0 or f1 < lo for lo, hi in rs for f0, f1 in forbidden))


def window_caps_ok(summaries):
    """Pure. Every replayed window phase ran at its own cap: 10,000 up to index 215, the long cap of its stage after."""
    return bool(summaries) and all(int(s['max_frames']) == (CAP10 if int(i) <= START_X else CAPS[int(s['stage'])]) for i, s in summaries.items())


def amendment(events, p, k, job=None):
    """Pure. The event that allows lineage p to continue after index k: the preregistration (a planned segment 2) or an 'M183 Amendment' (a wall stop).
    An entry is {k, hard_stop, from_job} or a list of them; with `job`, only an entry for that job counts."""
    for e in events:
        if e.get('kind') == 'experiment_plan' and str(e.get('intervention', '')).startswith((PREREG_MARK, AMEND_MARK)):
            x = ((e.get('metrics') or {}).get('continue') or {}).get(str(p)) or []
            for y in x if isinstance(x, list) else [x]:
                if int(y['k']) == int(k) and (job is None or y.get('from_job') == job):
                    return dict(y, event_id=e['event_id'])
    return None


def checks_passed(out_dir=None):
    d = pathlib.Path(out_dir or OUT_DIR) / 'checks'
    fs = [d / k / 'checks.json' for k in CHECKS_STOP]
    if not all(f.exists() for f in fs):
        return False
    r = [json.loads(f.read_text()) for f in fs]
    return all(x.get('pass') is True and x.get('base') == _CFG['base'] for x in r)


def _events():
    return [json.loads(x) for x in (HERE / 'trajectory' / 'events.jsonl').read_text().splitlines() if x.strip()]


# ------------------------------------------------------------------ sources of the rebound round
def labels_source183(p, i):
    """Committed labels / skill directory of index i: the recipe through 143, M153's chain 144..179, SAFE-215's 180..215, X's 216..251."""
    if i <= m149.SHORT_HI:
        return _ORIG['labels_source'](p, i)
    if i <= 179:
        return _ORIG['dbt_dir'](p)
    if i <= START_X:
        return _ORIG['safe215_dir'](p)
    if i <= HI_X and _CFG['round'] == 'm183':
        return x_dir(p)
    raise ValueError(f'no committed labels for index {i}')


def parent_model183(p, seg):
    """Segment 2: the parent (pinned sha == file == state == runner manifest): X-251, or SAFE-215 in round x. Segment 3 (audit): this chain's end (same gate)."""
    j = d74.SEGMENTS[seg][0]
    mf = (d74.safe215_dir(p) if seg == 2 else chain_dir(p)) / f'cp1_model_phase{j}.pt'
    h = m149._gated_sha(mf, j)
    if h is None or sha256(mf) != h or (seg == 2 and h != d74.SAFE215_SHA[p]):
        raise SystemExit(f'M183 parent model gate failed for {p}, segment {seg}')
    return mf, h


class Cap(int):
    """The window holds phases with different caps: M143's one-number check accepts any cap of this recipe; `window_caps_ok` is exact."""
    def __eq__(self, o):
        return int(o) in set(CAPS.values())
    __hash__ = int.__hash__


def with_window_caps(prepare, rec, *args):
    """prepare(*args) (which fills rec['window']) with the exact per-phase cap check; None if any window phase ran at another cap."""
    saved, m143.CAP10 = m143.CAP10, Cap(CAP10)
    try:
        ws = prepare(*args)
    finally:
        m143.CAP10 = saved
    rec['window_caps'] = window_caps_ok((rec.get('window') or {}).get('summaries') or {})
    return ws if rec['window_caps'] else None


def prepare183(a, R, bud, p, rec, names):
    ws = with_window_caps(_ORIG['prepare174'], rec, a, R, bud, p, rec, names)
    rec.update(m183_driver_sha256=sha256(__file__), base=_CFG['base'])
    return ws


def wire_caps():
    """The long caps in every process that trains or replays a phase after index 215 (_CFG['caps'])."""
    def apply149():
        m75 = _ORIG['apply149']()                                               # fails closed unless every cap is the recipe's 10,000
        if _CFG['caps']:
            m75.m61.TRAIN_CAP.update(CAPS)
        return m75

    def wire(seg=2):
        m = _ORIG['wire163'](seg)
        if _CFG['caps']:
            m143.CAPS = {k: (dict(v) if k == m143.SHORT else dict(CAPS)) for k, v in m143.CAPS.items()}
        return m
    m149.apply149, m163.wire = apply149, wire


def me(rnd=None):
    return [sys.executable, str(pathlib.Path(__file__).resolve())] + (['--round', 'x'] if (rnd or _CFG['round']) == 'x' else [])


def rebind183(old_block=False):
    """This round's names, indices and sources on M174's module globals (its functions read them at call time), then M174's own rebind174 hands them down the pinned stack.
    old_block: the window-restore child, which replays games of the parent chain (its rollout block, its caps)."""
    b, rnd = X(), _CFG['round']
    start, lo, hi = ROUNDS[rnd]
    m = rnd == 'm183'
    _CFG['caps'] = m or not old_block                                           # round x: SAFE-215's window was played at 10,000
    d74._ORIG.update(block=dict(b['block'] if m else _ORIG['block']), width=b['width'] if m else _ORIG['width'])
    seg = {0: (143, 144, 215), 1: (START_X, LO_X, HI_X), 2: (START, LO, HI), 3: (HI, HI + 1, HI + 36)} if m else \
        {0: (143, 144, 179), 1: (179, 180, 215), 2: (START_X, LO_X, HI_X), 3: (HI_X, HI_X + 1, HI_X + 36)}
    for k, v in dict(TASK_ID=TASK_ID, EXPERIMENT=EXPERIMENT, PREREG_MARK=PREREG_MARK, CP1_MARK=CP1_MARK, OUT_DIR=OUT_DIR, JOBS={k: JOBS[k] for k in ('checks', 'train')}, ME=me(),
                     BLOCK174=dict(BLOCK183), BLOCK_WIDTH174=WIDTH183, cand=cand, chain_dir=chain_dir, checks_passed=checks_passed, SEGMENTS=seg, START=start, LO=lo, HI=hi,
                     N_PHASES=hi + 1, AUDIT174=dict(AUDIT if m else {p: j - 36 for p, j in AUDIT.items()}), safe215_dir=x_dir if m else _ORIG['safe215_dir'],
                     SAFE215_SHA=dict(_CFG['sha'] if m else _ORIG['SAFE215_SHA']), labels_source174=labels_source183, parent_model174=parent_model183, prepare174=prepare183,
                     block_ok=lambda blocks, width, forbidden: block_ok(blocks, width)).items():
        if not hasattr(d74, k):
            raise SystemExit(f'm174 has no {k}')
        setattr(d74, k, v)
    m149.LANE_A149 = LANE if not old_block else b['lane'] if m else (170000, 179999)      # the recipe's rollout-range guard
    m168.PLUMBING = {k: (s, x, PHASE, m168.WEIGHT) for k, (s, x) in SMOKES.items()}       # which (stage, difficulty) a step-0 phase may ask for
    wire_caps()
    d74.rebind174(old_block=old_block)
    want = CAPS if _CFG['caps'] else {s: CAP10 for s in CAPS}
    if m168.TASK_ID != TASK_ID or m168.PREREG_MARK != PREREG_MARK or (m143.START, m143.LO, m143.HI, m143.N_PHASES143) != (start, lo, hi, hi + 1) \
            or m163.chain_dir(LINEAGE) != chain_dir(LINEAGE) or m143.CAPS[SAFE] != want or m143.apply143 is not m149.apply149 \
            or m149.BLOCK149 != (d74._ORIG['block'] if old_block else BLOCK183) or [m149.scale_sd(j) for j in (lo, hi)] != [m149.SCHEDULE[j % 12] for j in (lo, hi)]:
        raise SystemExit('M183: unexpected wiring')
    return d74


def m175():
    """M175's module under this driver's names (base safem251 only)."""
    import m175_shield_inputs_train as t
    import m180_moving_labels as m180                                           # noqa: F401  (sets M175's names at import; replaced here)
    vars(t).update(TASK_ID=TASK_ID, EXPERIMENT=EXPERIMENT, PREREG_MARK=PREREG_MARK, CP1_MARK=CP1_MARK, OUT_DIR=OUT_DIR, JOBS={k: JOBS[k] for k in ('checks', 'train')},
                   BLOCK175=dict(BLOCK183), BLOCK_WIDTH175=WIDTH183, LANE_B=LANE, ME=me(), cand=cand, chain_dir=chain_dir, checks_passed=checks_passed, rebind175=rebind183)
    return t


# ------------------------------------------------------------------ children
def saves_weights(j, smoke):
    return smoke or avg.LO <= j <= avg.HI


def cmd_phase(argv):
    """X's own phase child under this round's wiring + the copy of the phase-end weights (276..287 and step 0)."""
    argv = list(argv)
    import m67_v4_demo_ppo as m67
    d = rebind183()
    j, cdir, work = int(argv[argv.index('--phase') + 1]), pathlib.Path(argv[argv.index('--cdir') + 1]), pathlib.Path(argv[argv.index('--work-dir') + 1])
    smoke = '--smoke-stage' in argv
    if _CFG['round'] == 'x' and not smoke:
        sys.exit('round x: the step-0 identity phase only')
    inner = m169.install_skip

    def install_skip(frozen):
        inner(frozen)
        if _CFG['base'] == 'late251':
            import m179_late_caps as m179
            m179.install_killers(cdir, j)
        if saves_weights(j, smoke):
            m67.EXIT_HOOKS.append(lambda: avg.save_weights(work, cdir, j))
    m169.install_skip = install_skip
    if _CFG['base'] == 'late251':
        return d.cmd_phase(argv)
    t = m175()
    import m180_moving_labels as m180
    m180.install_hits(d, 'new')
    real = t.install_phase_records

    def install_phase_records(c, w, jj):
        real(c, w, jj)
        m180.install_late_record(d, cdir, work, j, 'new')
    t.install_phase_records = install_phase_records
    return t.cmd_phase(argv)


def cmd_restore(argv, audit=False):
    """Window replay (parent chain) or, with audit, a replay of this chain's own phase."""
    if _CFG['base'] == 'late251':
        rebind183(old_block=not audit)
        return d74.cmd_restore(argv, audit=audit)
    return m175().cmd_restore(argv, audit=audit)                                # calls rebind175 = rebind183


class Adapter:
    """What m175_continue.py asks its training module for."""
    cand = staticmethod(cand)
    m174 = staticmethod(lambda: d74)
    cmd_restore = staticmethod(lambda argv, audit=False: cmd_restore(argv, audit=audit))

    @staticmethod
    def rebind175(old_block=False):
        return rebind183(old_block=old_block)


def continuation():
    """m175_continue.py (pinned) for this round: indices, module, child command."""
    import m175_continue as mc
    if (mc.START0, mc.HI) not in ((START_X, HI_X), (START, HI)):
        raise SystemExit('M183: unexpected continuation module')
    mc.START0, mc.HI, mc.ME = START, HI, me('m183')
    mc._D['m175'] = Adapter
    return mc


# ------------------------------------------------------------------ step 0
def smoke_check(cdir, s, x, j):
    """M163's plumbing conditions with this stage's own cap, every record of the base's child, the copied weights."""
    import torch
    cap, keep = CAPS[s], m149.CAP10
    m149.CAP10 = cap                                                            # read by m163.plumbing_result as "the cap", nowhere else in this call
    try:
        r = m163.plumbing_result(cdir, s, x, PHASE)
    finally:
        m149.CAP10 = keep
    r.update({k: json.loads((cdir / k / f'phase{j}.json').read_text()) for k in X()['records'] if k not in ('db', 'swept')})
    steps = read_gz(cdir / 'steps' / f'phase{j}.steps.jsonl.gz')
    r['longest_episode'] = max(q['k'] for q in steps) + 1
    w = torch.load(avg.weights_file(cdir, j), map_location='cpu', weights_only=False)
    r['weights'] = {'phase': w['phase'], 'source_sha256': w['source_sha256'], 'tensors': len(w['model'])}
    r['records_ok'] = bool(r.get('pass') is True and r['max_frames'] == cap and r['own']['ok'] is True and r['own']['moves'] == m165.OWN and r['safe']['ok'] is True
                           and r['safe']['weight'] == m168.WEIGHT and m169.skip_record_ok(r['skip'], False) and all(r[k]['ok'] is True for k in X()['records'] if k in r and k != 'db')
                           and (_CFG['base'] == 'late251' or r['m180']['hits_read'] == 'new'))
    r['stats'] = m165.stats_of(cdir, j)
    return r


def equal_to_x(c, j, ref=None):
    """Every committed file, record and update statistic of X's own step-0 phase (wall times dropped)."""
    import m175_continue as mc
    ref = ref or X()['smoke']
    u, v = m165.phase_files(c, j), m165.phase_files(ref, j)
    out = {k: u.get(k) == v.get(k) for k in sorted(set(u) | set(v))}
    for k in X()['records']:
        a, b = (mc.strip_wall(json.loads((q / k / f'phase{j}.json').read_text())) for q in (c, ref))
        for z in (a, b):
            z.pop('block_ms', None)
        out[f'record_{k}'] = a == b
    return out


def cmd_checks(a):
    _CFG['round'] = 'x' if a.part == 'identity' else 'm183'
    d, p = rebind183(), LINEAGE
    if _CFG['base'] == 'safem251':
        m175()
    m75 = m143.bind().apply87()
    m67, (start, j, _) = m75.m67, ROUNDS[_CFG['round']]
    out = OUT_DIR / 'checks' / a.part
    out.mkdir(parents=True, exist_ok=True)
    bud = m67.Budget(out / 'budget.json', 0, CHECKS_STOP[a.part])
    bud.write()
    R = m75.Run(a)
    rec = {'task': TASK_ID, 'part': a.part, 'base': _CFG['base'], 'cpu': m75.cpu_record(), 'lineage': p, 'library_sha256': sha256(a.library), 'pins': PIN,
           'parent_gates': {str(q): d.parent_model174(q, 2)[1] for q in PARENTS}, 'driver_sha256': sha256(__file__), 'caps': CAPS,
           'rollout_block': {str(q): [b, b + WIDTH183 - 1] for q, b in BLOCK183.items()}, 'audit_phases': {str(q): i for q, i in AUDIT.items()},
           'math_env': {k: os.environ.get(k) for k in ('ATEN_CPU_CAPABILITY', 'MKL_CBWR', 'ONEDNN_MAX_CPU_ISA', 'LANG', 'PYTHONUTF8')}}
    if a.part == 'identity' and m149.vendor_of(rec['cpu']['model_name']) != 'Intel':
        sys.exit('like for like needs the CPU vendor (Intel) of X\'s committed step-0 phase')

    def done(why=None):
        rec['decisions'] = sum(json.loads(bud.path.read_text())['charged'].values())
        rec.update({'pass': why is None and part_ok(rec), 'driver_sha256': sha256(__file__)})      # M149's prepare writes its own file's sha over this key
        if why:
            rec['failed'] = why
        _wj(out / 'checks.json', rec)
        print(json.dumps({k: rec.get(k) for k in ('part', 'pass', 'failed', 'decisions', 'window_ok', 'window_caps', 'start_ok', 'equal_to_x')}, indent=1, default=str))
        return 0 if rec['pass'] else 1
    names = {k: f'm183_{k}_of_{p}' for k in (('s6e',) if a.part == 'identity' else SMOKES)}
    ws = m143.prepare143(a, R, bud, p, rec, list(names.values()))
    rec['window_ok'] = bool((rec.get('window') or {}).get('ok'))
    if ws is None:
        return done(f'window restore before {j} failed')
    rec['start'] = {k: d.start_record(ws[n]) for k, n in names.items()}
    rec['start_ok'] = all(x['sha256'] == d.SAFE215_SHA[p] and x['skip_in_model'] and x['skip_norm'] > 0 and x['skip_adam_step'] for x in rec['start'].values())
    m114, rc = m143.wire114(SAFE), {}

    def one(k):
        (s, x), n = SMOKES[k], names[k]
        cmd = m114._phase_cmd(a, p, j, ws[n], out / 'smoke' / n, SAFE, ['--smoke-stage', str(s), '--smoke-difficulty', str(x), '--smoke-steps', str(PHASE), '--smoke-warmup', '0',
                                                                       '--weight', str(m168.WEIGHT)])
        rc[k] = R.job(bud, n, PHASE, cmd, str(out / f'{n}.log'), 0)[0]
    m75._threads([(one, (k,)) for k in names])
    if any(v != 0 for v in rc.values()):
        return done(f'phase rc {rc}')
    rec['smoke'] = {}
    for k, n in names.items():
        r = rec['smoke'][k] = smoke_check(out / 'smoke' / n, *SMOKES[k], j)
        r['weights_are_the_model'] = r['weights']['source_sha256'] == sha256(ws[n] / f'model_phase{j}.pt')
        (out / f'{n}.log').unlink(missing_ok=True)
    if a.part == 'identity':
        rec['equal_to_x'] = equal_to_x(out / 'smoke' / names['s6e'], j)
    return done()


def part_ok(r):
    """Pure."""
    s = r.get('smoke') or {}
    return bool(r.get('window_ok') and r.get('window_caps') and r.get('start_ok') and s and all(x['records_ok'] and x['weights_are_the_model'] for x in s.values())
                and s['s6e']['longest_episode'] > CAP10 and (r['part'] == 'round' and sorted(s) == sorted(SMOKES) or bool(r.get('equal_to_x')) and all(r['equal_to_x'].values())))


# ------------------------------------------------------------------ seeds
USED = [(170000, 190000 - 1), (190620, 199999), (200000, 209999), (42152, 42167), (43000, 43099)]


def only_scan_counters(obj, value, key=None):
    """Pure. True iff `value` occurs in a json value and every occurrence is the counter `seed_integers_scanned` of an earlier seed scan (a number of integers, no seed)."""
    seen = []

    def walk(o, k):
        if isinstance(o, dict):
            for q, v in o.items():
                walk(v, q)
        elif isinstance(o, list):
            for v in o:
                walk(v, k)
        elif o == value and not isinstance(o, bool):
            seen.append(k)
    walk(obj, key)
    return bool(seen) and set(seen) == {'seed_integers_scanned'}


def excuse_counters(x, root=HERE / 'evidence'):
    """M140's scan reads every integer under a key with 'seed' in it, so also the counters of earlier scans. A block whose only hits are such counters is free; the strict
    result stays in the record (`free_strict`)."""
    hits = [h for h in x['block_value_hits'] if str(h[0]).endswith('.json') and (root / h[0]).exists() and only_scan_counters(json.loads((root / h[0]).read_text()), h[1])]
    rest = x['n_block_value_hits'] - len(hits)
    other = not (x['ledger_seed_key_hits'] or x['ledger_text_hits'] or x['used_overlaps']) and x['in_lane_block']
    return dict(x, free_strict=x['free'], excused_scan_counters=hits, free=bool(x['free'] or (rest == 0 and other)))


def seed_scan():
    import fresh_eval_common as fec
    r = {f'{lo}-{hi}': excuse_counters(fec.seed_scan((lo, hi), LANE, USED, TASK_ID, _events(), {})) for lo, hi in SCAN_BLOCKS}
    return {'task': TASK_ID, 'blocks': r, 'free': all(x['free'] for x in r.values())}


# ------------------------------------------------------------------ runner
def gate_runner():
    if m143.prereg_id() is None or not checks_passed():
        sys.exit('M183 training needs the M183 preregistration and the passing step-0 checks')


def segment_tag(real, last_index=HI):
    """m90._save_ckpt under the resume tag unless the chain is complete at 287."""
    def save(w, cdir, j, tag):
        return real(w, cdir, j, tag if int(j) == last_index else 'resume')
    return save


def cmd_train(a):
    end = X()['seg1_end']
    if a.hard_stop > seg_stop():
        sys.exit('per-job hard stop above the segment line')
    rebind183()
    gate_runner()
    if _CFG['base'] == 'safem251':
        m175()
    import m90_scale_distill as m90
    m90._save_ckpt = segment_tag(m90._save_ckpt)
    m143.HI = end                                                               # this runner process only; the phase children wire 252..287 themselves
    return m143.cmd_train(a)


def cmd_cont(a):
    """Continue one lineage from the committed resume state of --from-job (planned segment 2, or a wall stop)."""
    p, k = int(a.parent), int(a.k)
    job = RESULTS / a.from_job / f'train-{SAFE}-{p}'
    rebind183()
    gate_runner()
    if _CFG['base'] == 'safem251':
        m175()
    mc = continuation()
    if mc.resume_gate(job, p, k, cand(p)) is None:
        sys.exit(f'no gated resume checkpoint for {p} at {k} in {a.from_job}')
    am = amendment(_events(), p, k, a.from_job)
    if am is None or a.hard_stop > int(am['hard_stop']):
        sys.exit(f'no event allows {p} to continue at {k} from {a.from_job} with this stop')
    mc.AMEND_MARK = am['event_id']
    prep = mc.prepare_cont
    mc.prepare_cont = lambda aa, R, bud, q, rec, names, kk, src: with_window_caps(prep, rec, aa, R, bud, q, rec, names, kk, src)
    mc.wire_cont(p, k, job)
    return m143.cmd_train(a)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    opt = {}
    for key in ('--round', '--chain-root'):
        if key in argv:
            i = argv.index(key)
            opt[key] = argv[i + 1]
            del argv[i:i + 2]
    if opt.get('--round') not in (None, 'x'):
        sys.exit('--round x: the step-0 identity only')
    _CFG['round'] = opt.get('--round') or 'm183'
    if not argv or argv[0] in ('-h', '--help'):
        print(__doc__)
        return 0
    if argv[0] == 'phase':
        return cmd_phase(argv)
    if argv[0] == 'restore':
        audit, argv = '--audit' in argv, [x for x in argv if x != '--audit']
        if '--chain-root' in opt:
            return continuation().cmd_restore(argv, opt['--chain-root'])
        return cmd_restore(argv, audit=audit)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    for name in ('m183-checks', 'm183-train', 'm183-cont'):
        s = sub.add_parser(name)
        for k in ('library', 'resource-path', 'nothreads-shim', 'out-dir', 'work-dir'):
            s.add_argument(f'--{k}', required=True)
        s.add_argument('--nproc', type=int, default=os.cpu_count() or 2)
        s.add_argument('--label-procs', type=int, default=1)
        s.add_argument('--wall-limit-s', type=float, default=m143.JOB_WALL_S)
        if name == 'm183-checks':
            s.add_argument('--part', choices=sorted(CHECKS_STOP), required=True)
            continue
        s.add_argument('--hard-stop', type=int, required=True)
        s.add_argument('--parent', required=True, choices=[str(p) for p in PARENTS])
        s.add_argument('--arm', choices=[SAFE], default=SAFE)
        if name == 'm183-cont':
            s.add_argument('--from-job', required=True)
            s.add_argument('--k', required=True, type=int)
    s = sub.add_parser('audit')
    for k in ('library', 'resource-path', 'work-dir'):
        s.add_argument(f'--{k}', required=True)
    s.add_argument('--nproc', type=int, default=os.cpu_count() or 2)
    sub.add_parser('seed-scan')
    a = ap.parse_args(argv)
    if a.mode == 'seed-scan':
        r = seed_scan()
        _wj(OUT_DIR / 'seed_scan.json', r)
        print(json.dumps(r, indent=1, default=str)[:3000])
        return 0 if r['free'] else 1
    if a.mode == 'audit':
        rebind183()
        return m157.cmd_audit(a)
    return {'m183-checks': cmd_checks, 'm183-train': cmd_train, 'm183-cont': cmd_cont}[a.mode](a)


if __name__ == '__main__':
    sys.exit(main())
