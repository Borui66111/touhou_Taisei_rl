#!/usr/bin/env python3
"""M175 CP1 report over continued chains: REPORT-ONLY rewiring (lane B; the worker's 07:57 resume point 2, accepted by the supervisor 08:05 / Cycle 137).

Why: M175's train report (m175_shield_inputs_train.train_report -> M174's -> M163's train_integrity -> M143's lineage_report) reads ONE job per lineage,
`<results>/m175-train-20261219/train-safe-<p>`. A lineage continued under Amendment A (or A2) ends in a later job whose chain dir holds the WHOLE chain
216..251 (indices 216..k copied, sha-checked, from the stopped job; m175_continue.prepare_cont). Nothing in the rules changes; only WHICH directory the
pinned report code reads:
  * a virtual results dir (temporary; every other job is a symlink to the committed one) in which `m175-train-20261219/train-safe-<p>` is a symlink to the
    LAST committed job of lineage p (the one holding index 251); the pinned report code is called on it unchanged (m174.RESULTS -> the virtual dir);
  * M143's lineage_report is wrapped for a continued lineage only, where its one-job fields would be wrong: `parent_ok` (the last job's parent is the
    gated resume model, not SAFE-215) = the FIRST job's parent == SAFE-215 AND every continuation link is gated (the stopped job's resume model sha in
    its SHA256SUMS == the continuation's recorded resume_model_sha256 == the continuation runner's parent sha; the stopped job's chain ended at that k);
    `manifest_ok` / `window_ok` over every job; `decisions` = the sum of the jobs' runner decisions. `pass` is recomputed with M143's own formula.
    The raw one-job values are kept next to them (`*_last_job_raw`).
The CP1 rule, its bar (0.068354), the killer counts and every integrity condition are the pinned code's. Nothing is played here; the audit replays are
M175's own `audit` mode (indices 219 / 223 / 224 lie in the copied parts, which are sha-equal to the first job's files).
Then the DATASET_CARD is rebuilt (m175_dataset_card.py) because M175's train report rewrites it from M174's card.
Usage: python3 research/rsi/m175_cp1_report.py train-report
"""
from __future__ import annotations

import json
import os
import pathlib
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
import m175_dataset_card as card  # noqa: E402

RESULTS = HERE / 'fanout' / 'results'
JOB_TRAIN = card.JOBS[0]
LINE_KEYS = ('manifest_ok', 'window_ok', 'parent_ok', 'rows_ok', 'schedule_ok', 'caps_ok', 'lengths_ok', 'labels_ok', 'seeds_ok', 'model_sha_ok')  # m143.lineage_report


def job_dirs(p, results=RESULTS):
    return [pathlib.Path(results) / s['job'] / f'train-safe-{p}' for s in card.segments(p, results)]


def virtual_results(tmp, results=RESULTS):
    """tmp/<job> -> results/<job> for every committed job but M175's training job; tmp/m175-train-20261219/train-safe-<p> -> the last job of p."""
    tmp, results = pathlib.Path(tmp), pathlib.Path(results)
    for x in results.iterdir():
        if x.name != JOB_TRAIN:
            os.symlink(x.resolve(), tmp / x.name)
    (tmp / JOB_TRAIN).mkdir()
    out = {}
    for p in card.PARENTS:
        js = job_dirs(p, results)
        if js:
            os.symlink(js[-1].resolve(), tmp / JOB_TRAIN / f'train-safe-{p}')
            out[p] = js[-1].parent.name
    return out


def _runner(jd, p):
    return json.loads((jd / 'train' / f'runner_safe_{p}.json').read_text())


def links(p, results=RESULTS):
    """Every continuation link of lineage p gated: [{from, to, k, ok, ...}]."""
    js, out = job_dirs(p, results), []
    for a, b in zip(js, js[1:]):
        ra, rb = _runner(a, p), _runner(b, p)
        cont, ch = rb.get('continuation') or {}, ra.get('chain') or {}
        k = cont.get('k')
        man = card.manifest(a)
        h = man.get(f'{card.cand(p)}/resume_model_phase{k}.pt')
        ok = bool(k is not None and not ch.get('complete') and int(ch.get('last_completed_index', -1)) == int(k)
                  and h is not None and cont.get('resume_model_sha256') == h == (rb.get('parent') or {}).get('sha256')
                  and pathlib.Path(cont.get('from_job', '')).name == a.name and pathlib.Path(cont.get('from_job', '')).parent.name == a.parent.name)
        out.append({'from': a.parent.name, 'to': b.parent.name, 'k': k, 'resume_sha256': h, 'amendment_mark': cont.get('amendment_mark'), 'ok': ok})
    return out


def fix_lineage(r, p, safe215_sha, check_manifest, results=RESULTS):
    """Pure but for reading committed files. M143's one-job lineage report of the LAST job -> the whole continued chain's fields (see module doc)."""
    js = job_dirs(p, results)
    r['jobs'] = [j.parent.name for j in js]
    if len(js) <= 1:
        return r
    rs = [_runner(j, p) for j in js]
    lk = links(p, results)
    for k in ('parent_ok', 'manifest_ok', 'window_ok', 'decisions'):
        r[f'{k}_last_job_raw'] = r.get(k)
    r['continuation_links'] = lk
    r['parent_ok'] = bool((rs[0].get('parent') or {}).get('sha256') == safe215_sha and all(x['ok'] for x in lk))
    r['manifest_ok'] = all(not check_manifest(j) for j in js)
    r['window_ok'] = all((x.get('window') or {}).get('ok') for x in rs)
    r['decisions_by_job'] = {j.parent.name: int(x['decisions']) for j, x in zip(js, rs)}
    r['decisions'] = sum(r['decisions_by_job'].values())
    r['pass'] = bool((r.get('chain') or {}).get('complete') and all(r[k] for k in LINE_KEYS))
    r['report_only_rewiring'] = 'm175_cp1_report.py: whole continued chain (last job); parent / manifest / window / decisions over every job'
    return r


def wire(d, results=RESULTS):
    """Wrap the pinned M143 lineage_report (module attribute, read at call time by M163's train_integrity)."""
    import m115_late_combo as m115
    inner = d.m143.lineage_report
    if getattr(inner, 'm175_cp1', False):
        return

    def lineage_report(p, arm, *rest, **kw):
        r = inner(p, arm, *rest, **kw)
        return fix_lineage(r, p, d.m143.LATEH_SHA[p], m115.check_manifest, results)
    lineage_report.m175_cp1 = True
    d.m143.lineage_report = lineage_report


def retarget(tmp, real=RESULTS):
    """Every loaded module of this directory: a module global or a function default equal to the committed results dir -> the virtual dir (the
    pinned code binds `results=RESULTS` defaults at import and checks e.g. m163.chain_dir(p) == m174.chain_dir(p), so all must point at one dir)."""
    import inspect
    real, tmp, n = pathlib.Path(real), pathlib.Path(tmp), 0
    for mod in list(sys.modules.values()):
        f = getattr(mod, '__file__', None)
        if not f or pathlib.Path(f).resolve().parent != HERE or mod.__name__ in ('m175_cp1_report', 'm175_dataset_card', '__main__'):
            continue                                                         # this module and the card read the committed dirs
        for k, v in list(vars(mod).items()):
            if isinstance(v, pathlib.PurePath) and pathlib.Path(v) == real:
                setattr(mod, k, tmp)
                n += 1
            elif inspect.isfunction(v) and v.__defaults__ and any(isinstance(x, pathlib.PurePath) and pathlib.Path(x) == real for x in v.__defaults__):
                v.__defaults__ = tuple(tmp if isinstance(x, pathlib.PurePath) and pathlib.Path(x) == real else x for x in v.__defaults__)
                n += 1
    return n


def cmd_train_report():
    import m175_shield_inputs_train as m175
    with tempfile.TemporaryDirectory(prefix='.m175_cp1_virtual_', dir=HERE) as t:   # inside HERE: the pinned card code writes paths relative to it (never committed)
        last = virtual_results(t)
        d = m175.rebind175()                                                  # imports the whole pinned stack
        n = retarget(t)
        wire(d)
        real = m175.rebind175

        def rebind(old_block=False):                                          # train_report calls rebind175 again: keep the virtual dir and the wrap
            retarget(t)
            x = real(old_block)
            retarget(t)
            wire(x)
            return x
        m175.rebind175 = rebind
        try:
            rc = m175.train_report()
        finally:
            m175.rebind175 = real
    f = m175.OUT_DIR / 'train' / 'train.json'
    tr = json.loads(f.read_text())
    tr['report_only_rewiring'] = {'module': 'm175_cp1_report.py', 'last_job': {str(p): j for p, j in last.items()}, 'retargeted_names': n,
                                  'note': 'report-only: the pinned report code read the whole continued chain of each lineage (disclosed; supervisor 08:05)'}
    m175._wj(f, tr)
    card.main([])
    return rc


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ['train-report']:
        return cmd_train_report()
    print(__doc__)
    return 2


if __name__ == '__main__':
    sys.exit(main())
