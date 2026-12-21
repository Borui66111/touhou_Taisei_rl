#!/usr/bin/env python3
"""M179 Amendment A: the narrow HELD-KEY RULE for skill labels without a confirmed Bomb (pure functions + one loader; no simulator, no torch).

Supervisor ruling, Cycle 141 (brief claude/taisei-rsi-worker-brief-20261221.md, paragraph "Amendment, Cycle 141"), on M179's checkpoint 0 (T-20261128-602). Binding for
M180 too, under M180's own amendment event. The strict check (M143 Amendment A: labels == confirmed Bombs) is still computed and reported next to it, unchanged.
A label without a confirmed Bomb passes iff
  (1) alive before and after the step, Bomb mask-valid, label = the rule's request, stock unchanged;
  (2) it lies in an unbroken run of requests (consecutive decisions of one episode; the whole maximal run is looked at) whose FIRST decision was Bomb-masked, with no
      accepted Bomb anywhere in the run;
  (3) every other part of the amended label check holds (rows ok, one label per decision, every confirmed Bomb is labelled, no refused label on a not-alive state);
  (4) at most 10 such labels and at most 2 such phases per lineage.
Anything else is still a failure.
"""
from __future__ import annotations

import gzip
import json
import pathlib

MAX_LABELS, MAX_PHASES = 10, 2
OTHERS = ('manifest_ok', 'window_ok', 'parent_ok', 'rows_ok', 'schedule_ok', 'caps_ok', 'lengths_ok', 'seeds_ok', 'model_sha_ok', 'db_ok', 'swept_ok', 'new_seeds_ok',
          'own_ok', 'safe_ok', 'skip_ok')                                       # every condition of the lineage report except labels_ok (chain and audit: below)


def request_run(requests, episodes, g):
    """Pure. First and last decision of the maximal unbroken run of requests around decision g, inside g's episode."""
    a = b = g
    while a - 1 in requests and episodes[a - 1] == episodes[g]:
        a -= 1
    while b + 1 in requests and episodes[b + 1] == episodes[g]:
        b += 1
    return a, b


def held_label(g, steps, valid, requests, bombs):
    """Pure. Conditions (1) and (2) for one label (decision g). valid[i] = Bomb allowed by the native mask at decision i; requests = set of the rule's requests;
    bombs = {decision: Bomb record}."""
    b, s = bombs.get(g), steps[g]
    out = {'decision': g, 'record': b is not None, 'request': g in requests}
    if b is None or g not in requests:
        return dict(out, ok=False)
    first, last = request_run(requests, [x['ep'] for x in steps], g)
    run = [bombs.get(i) for i in range(first, last + 1)]
    out.update(alive=bool(s['alive'] and s['post_alive'] and b['alive'][0] and b['alive'][1]), mask_valid=bool(valid[g]), requested=int(b['requested_skill']) == 1,
               stock_unchanged=int(b['bombs_before']) == int(b['bombs_after']) and int(b['bombs_used_delta']) == 0, run=[first, last],
               run_first_masked=not bool(valid[first]), run_without_bomb=all(x is not None and int(x['bombs_used_delta']) == 0 for x in run))
    out['ok'] = all(out[k] for k in ('alive', 'mask_valid', 'requested', 'stock_unchanged', 'run_first_masked', 'run_without_bomb'))
    return out


def held_phase(labels, valid, requests, bomb_rec, steps, strict):
    """Pure, one phase. strict = M143's amended_label_check of the phase. -> conditions (1)-(3)."""
    lab = [i for i, x in enumerate(labels) if int(x) == 1]
    bombs = {int(b['step']): b for b in bomb_rec.get('bombs', [])}
    conf = {g for g, b in bombs.items() if int(b.get('bombs_used_delta', 0)) > 0}
    req = {int(i) for i in requests}
    rest = [g for g in lab if g not in conf]
    held = [held_label(g, steps, valid, req, bombs) for g in rest]
    others = bool(strict['rows_ok'] and len(labels) == len(steps) == len(valid) and conf <= set(lab) and not strict['not_alive_not_accepted']
                  and req == {int(i) for i in bomb_rec.get('bomb_steps', [])})
    return {'labels': len(lab), 'confirmed': len(conf), 'strict_ok': bool(strict['ok']), 'held_key_labels': rest, 'held': held, 'others_ok': others,
            'ok': bool(others and all(x['ok'] for x in held))}


def held_lineage(phases):
    """Pure. phases = {index: held_phase record}; condition (4)."""
    n = {str(j): len(r['held_key_labels']) for j, r in phases.items() if r['held_key_labels']}
    return {'phases': len(phases), 'held_key_labels': sum(n.values()), 'held_key_by_phase': n, 'limits': {'labels': MAX_LABELS, 'phases': MAX_PHASES},
            'strict_failures': sorted(int(j) for j, r in phases.items() if not r['strict_ok']), 'cases': {j: phases[int(j)]['held'] for j in n},
            'ok': bool(phases and all(r['ok'] for r in phases.values()) and sum(n.values()) <= MAX_LABELS and len(n) <= MAX_PHASES)}


def load_phase(cdir, j, strict):
    import numpy as np
    c = pathlib.Path(cdir)

    def gz(f):
        with gzip.open(f, 'rt') as h:
            return [json.loads(x) for x in h]
    z, rows = np.load(c / 'skill' / f'phase{j}.labels.npz'), gz(c / 'skill' / f'phase{j}.rows.jsonl.gz')
    return held_phase(z['skill'].tolist(), z['mask'][:, 1].tolist(), [i for i, r in enumerate(rows) if int(r[6])], json.loads((c / 'bomb' / f'phase{j}.json').read_text()),
                      gz(c / 'steps' / f'phase{j}.steps.jsonl.gz'), strict)


def amend_lineage(r, cdir, n_phases):
    """One lineage report r (never changed here) -> the held-key record; pass = every other condition of the report + the held-key rule on every phase."""
    h = held_lineage({int(j): load_phase(cdir, int(j), s) for j, s in r['amended_label_check'].items()})
    h['other_conditions'] = {**{k: r[k] is True for k in OTHERS}, 'complete': r['chain'].get('complete') is True, 'audit': r['audit'].get('pass') is True,
                             'all_phases': len(r['amended_label_check']) == n_phases}
    h['strict_labels_ok'] = bool(r['labels_ok'])
    h['pass'] = bool(h['ok'] and all(h['other_conditions'].values()))
    return h


def amended_open(events, checkpoint_mark, checkpoint, key, amend_mark):
    """Pure. The FIRST event of that checkpoint is an unambiguous success, or a LATER experiment_plan event starting with amend_mark names it as a parent (as M153 / M169)."""
    for i, e in enumerate(events):
        m = e.get('metrics') or {}
        if e.get('kind') == 'measurement' and str(e.get('intervention', '')).startswith(checkpoint_mark) and m.get('checkpoint') == checkpoint:
            return bool((e.get('status') == 'succeeded' and m.get(key) is True) or amendment_of(events[i + 1:], amend_mark, e.get('event_id')) is not None)
    return False


def amendment_of(events, amend_mark, parent):
    """Pure. ID of the first experiment_plan event that starts with amend_mark and names `parent` (None: there is none)."""
    return next((x['event_id'] for x in events if parent and x.get('kind') == 'experiment_plan' and str(x.get('intervention', '')).startswith(amend_mark)
                 and parent in x.get('parent_ids', [])), None)
