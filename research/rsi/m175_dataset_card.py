#!/usr/bin/env python3
"""M175 DATASET_CARD (lane B; audit run 35 note 2 / run 36 note 1: "M175 needs a card ... before CP1 counts").

The training data of M175 = the rollouts and labels of indices 216..251 of the three SAFE-L chains (48500 / 48600 / 48700), played by the runner jobs
m175-train-20261219 and, for a lineage that stopped at its wall limit, its continuation(s) m175-train-cont-20261219 (Amendment A, T-20261128-589) and
m175-train-cont2-20261219 (Amendment A2, supervisor NOTE 2026-12-19 08:05). A continuation's chain dir holds the WHOLE chain 216..k (the stopped job's
per-phase outputs copied, sha-checked against its SHA256SUMS, by m175_continue.prepare_cont) plus k+1..; the card lists the files of the last job of
each lineage and checks every copied file against the job that played it.

Everything is read from committed files (stdlib only; nothing played, no model loaded): runner records, budget files, phases.jsonl, the chain files.
The generic fields (labels, losses, schedule, caps, recipe) are M174's committed card (same recipe, same schedule; M175's single switch is the inputs),
overridden where M175 differs. M175's own train-report (m175_shield_inputs_train.train_report) also writes train/DATASET_CARD.json from M174's card;
this script is run AFTER it and its card is the one committed (the train-report's version is kept in the card under `train_report_card_fields`).
Usage: python3 research/rsi/m175_dataset_card.py [--check]   (--check: recompute and compare with the committed card, write nothing)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULTS = HERE / 'fanout' / 'results'
OUT = HERE / 'evidence' / 'm175_shield_inputs_20261219' / 'train' / 'DATASET_CARD.json'
M174_CARD = HERE / 'evidence' / 'm174_second_round_20261218' / 'train' / 'DATASET_CARD.json'
JOBS = ('m175-train-20261219', 'm175-train-cont-20261219', 'm175-train-cont2-20261219')
PARENTS = (48500, 48600, 48700)
LO, HI = 216, 251
BLOCK = {48500: 188456, 48600: 188756, 48700: 189056}                      # m175_shield_inputs_train.BLOCK175 (width 300)
WIDTH = 300
PER_PHASE = (('labels', 'labels/phase{j}.npz'), ('skill_labels', 'skill/phase{j}.labels.npz'), ('skill_rows', 'skill/phase{j}.rows.jsonl.gz'),
             ('steps', 'steps/phase{j}.steps.jsonl.gz'), ('inputs175', 'inputs175/phase{j}.json'))
SCHED = {0: (3, 3), 1: (5, 1), 2: (4, 3), 3: (3, 4), 4: (6, 1), 5: (2, 3), 6: (3, 3), 7: (5, 2), 8: (4, 4), 9: (2, 4), 10: (6, 1), 11: (4, 3)}  # M174 card
EXCLUDED = ('dev 42152-42167, the sealed range 43000-43099, M175 CP2 182552-182631, pipelines 187570-187579, every lane-A block '
            '(M174 172000-172899 and CP2 178906-178985, M176 / M178 whole-game seeds and pipelines)')


def sha(f):
    h = hashlib.sha256()
    with open(f, 'rb') as x:
        for b in iter(lambda: x.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def cand(p):
    return f'm175_safe_of_{p}'


def rel(f):
    return pathlib.Path(f).relative_to(HERE).as_posix()


def _rows(f):
    return [json.loads(x) for x in pathlib.Path(f).read_text().splitlines() if x.strip()]


def manifest(job_dir):
    return {r: h for h, _, r in (x.partition('  ') for x in (pathlib.Path(job_dir) / 'SHA256SUMS').read_text().splitlines() if x.strip())}


def segments(p, results=RESULTS):
    """The committed jobs of lineage p in order: which indices each played, its stop / rc, charged decisions, CPU, wall."""
    segs, prev = [], LO - 1
    for job in JOBS:
        d = pathlib.Path(results) / job / f'train-safe-{p}'
        if not (d / 'runner_job.json').exists():
            continue
        rj = json.loads((d / 'runner_job.json').read_text())
        tr = json.loads((d / 'train' / f'runner_safe_{p}.json').read_text())
        bud = json.loads((d / 'train' / f'budget_safe_{p}.json').read_text())
        ch, cont = tr.get('chain') or {}, tr.get('continuation') or {}
        last = int(ch['last_completed_index'])
        window = [i for i, _ in cont['window']] if cont else list(range(208, 216))
        segs.append({'job': job, 'job_dir': rel(d), 'rc': rj.get('rc'), 'cpu': (rj.get('cpu') or {}).get('model_name'), 'run_id': (rj.get('run') or {}).get('GITHUB_RUN_ID'),
                     'wall_s': rj.get('wall_s'), 'hard_stop': int(rj['args'][rj['args'].index('--hard-stop') + 1]) if '--hard-stop' in rj.get('args', []) else None,
                     'played': [prev + 1, last], 'complete': bool(ch.get('complete')), 'stopped_resume': None if ch.get('complete') else ch.get('checkpoint'),
                     'charged': sum(bud['charged'].values()), 'aux_fifo_start': window,
                     'aux_fifo_source': ("SAFE-215's chain (M169 index 208..215), digest-checked replay" if not cont else
                                         f"{cont['from_job']} indices {window[0]}..{window[-1]} (digest-checked replay by M175's audit child)"),
                     'continuation': {k: cont[k] for k in ('amendment_mark', 'from_job', 'k', 'resume_model_sha256', 'next_episode_index', 'copied_files')} if cont else None})
        prev = last
    return segs


def lineage(p, results=RESULTS):
    segs = segments(p, results)
    if not segs:
        return {'segments': [], 'complete': False}
    last = pathlib.Path(results) / segs[-1]['job'] / f'train-safe-{p}'
    c = last / cand(p)
    files, copied_bad, missing = {}, [], []
    owner = {}
    for s in segs:
        for j in range(s['played'][0], s['played'][1] + 1):
            owner[j] = pathlib.Path(results) / s['job'] / f'train-safe-{p}'
    mans = {s['job']: manifest(pathlib.Path(results) / s['job'] / f'train-safe-{p}') for s in segs}
    for j in range(LO, HI + 1):
        for kind, pat in PER_PHASE:
            f = c / pat.format(j=j)
            if not f.exists():
                missing.append(f'{kind}:{j}')
                continue
            h = sha(f)
            files.setdefault(kind, []).append({'index': j, 'path': rel(f), 'sha256': h})
            o = owner.get(j)
            if o is not None and o != last:                                   # a copied file: equal to the one the playing job committed
                if mans[o.parent.name].get(f'{cand(p)}/{pat.format(j=j)}') != h or sha(o / cand(p) / pat.format(j=j)) != h:
                    copied_bad.append(f'{kind}:{j}')
            if mans[segs[-1]['job']].get(f'{cand(p)}/{pat.format(j=j)}') != h:
                copied_bad.append(f'manifest:{kind}:{j}')
    ph = {int(r['phase']): r for r in _rows(c / 'phases.jsonl')}
    seeds = [s for j in sorted(ph) for s in ph[j]['game_seeds']]
    lo, hi = BLOCK[p], BLOCK[p] + WIDTH - 1
    sched_bad = sorted(j for j, r in ph.items() if int(r['stage']) != SCHED[j % 12][0])
    return {'segments': segs, 'whole_chain_dir': rel(c), 'complete': (c / f'cp1_model_phase{HI}.pt').exists() and not missing,
            'indices_present': sorted(ph), 'missing_files': missing, 'copied_or_manifest_mismatch': copied_bad,
            'decisions_in_phases': sum(int(r['decisions']) for r in ph.values()), 'charged_all_jobs': sum(s['charged'] for s in segs),
            'game_seeds': {'count': len(seeds), 'unique': len(set(seeds)) == len(seeds), 'min': min(seeds) if seeds else None,
                           'max': max(seeds) if seeds else None, 'block': [lo, hi], 'all_in_block': all(lo <= s <= hi for s in seeds)},
            'schedule_stage_mismatch': sched_bad, 'torch_seed_range': [min(int(r['torch_seed']) for r in ph.values()), max(int(r['torch_seed']) for r in ph.values())] if ph else None,
            'files': files}


def build(results=RESULTS):
    base = json.loads(M174_CARD.read_text())
    per = {str(p): lineage(p, results) for p in PARENTS}
    jobs_used = sorted({s['job'] for x in per.values() for s in x['segments']}, key=JOBS.index)
    card = {k: base[k] for k in ('arm', 'decisions_per_phase', 'executed_moves', 'extra_loss', 'labels', 'licence', 'schedule', 'segment', 'train_cap_frames')}
    card.update({
        'name': "M175 SAFE-L training rollouts and labels (M169's recipe continued from SAFE-215 with 18 appended shield hit-time inputs, indices 216..251)",
        'task': 'M175', 'created_by': 'lane B worker', 'source': 'GitHub-hosted runner jobs ' + ', '.join(jobs_used),
        'parents': base['parents'],
        'inputs': ('630 per decision: x[:612] as M169 / M174 (x[552:570] = first-hit frames of the swept projectile test, tti_fork_swept 1cef4bff); '
                   'x[612:630] = m172.encoded(m172.Final().first(snapshot)), the final stack\'s shield first-hit frames per held move (QA-20: reads simulator '
                   'values not on screen); Final\'s histories restart at every episode start'),
        'policy': 'the recipe network + skip layer + add_in (Linear 18 -> 128, no bias, zero-initialised, Adam state from step 0) on x[612:630]',
        'aux_fifo_start': {p: [{'job': s['job'], 'indices': s['aux_fifo_start'], 'source': s['aux_fifo_source']} for s in x['segments']] for p, x in per.items()},
        'seeds': {'rollouts': {str(p): [BLOCK[p], BLOCK[p] + WIDTH - 1] for p in PARENTS}},
        'seeds_note': 'new lane-B rollout block 188456-189355, episode counter from 0 at index 216; a continuation continues the counter from its resume state '
                      '(no seed twice in a chain)',
        'excluded': EXCLUDED,
        'stored_per_phase': [k for k, _ in PER_PHASE] + ['records: bomb, db, difficulty, own, safe, skip, swept, m67_phase_meta, m75_buffer, telemetry'],
        'continuations': 'Amendment A T-20261128-589 (m175_continue.py); Amendment A2 per supervisor NOTE 2026-12-19 08:05 (m175_continue_a2.py) if used',
        'per_lineage': per,
        'complete': all(x['complete'] for x in per.values()),
        'checks_ok': all(not x['copied_or_manifest_mismatch'] and x['game_seeds']['unique'] and x['game_seeds']['all_in_block'] and not x['schedule_stage_mismatch']
                         for x in per.values() if x['segments']),
    })
    return card


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--check', action='store_true')
    a = ap.parse_args(argv)
    card = build()
    prev = json.loads(OUT.read_text()) if OUT.exists() else None
    if prev and 'train_report_card_fields' in prev:
        card['train_report_card_fields'] = prev['train_report_card_fields']
    elif prev and prev.get('task') == 'M175' and 'per_lineage' not in prev:
        card['train_report_card_fields'] = {k: v for k, v in prev.items() if not k.startswith('files')}
    summary = {'complete': card['complete'], 'checks_ok': card['checks_ok'],
               'per_lineage': {p: {'jobs': [s['job'] for s in x['segments']], 'present': len(x.get('indices_present', [])),
                                   'mismatch': x.get('copied_or_manifest_mismatch'), 'seeds': x.get('game_seeds')} for p, x in card['per_lineage'].items()}}
    if a.check:
        same = prev == card
        print(json.dumps(dict(summary, equal_to_committed=same), indent=1))
        return 0 if same else 1
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(card, indent=1, sort_keys=True) + '\n')
    print(json.dumps(summary, indent=1))
    return 0 if card['checks_ok'] else 1


if __name__ == '__main__':
    sys.exit(main())
