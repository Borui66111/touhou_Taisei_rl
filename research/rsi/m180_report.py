#!/usr/bin/env python3
"""M180 checkpoint reports (S1 after segment 1, CP0 after segment 2): integrity of every training phase from the committed runner files + the report-only statistics +
the DATASET_CARD. Written before any training number was read. Nothing is played here except `audit` (M157's digest-checked replay of one phase per lineage).

A chain may be spread over several jobs (segment 1, wall-stop continuations, segment 2); each later job's chain dir holds the WHOLE chain up to its last index (earlier
phases copied, sha-checked by m175_continue.prepare_cont). The report reads the last job and gates every link.
INTEGRITY of a phase = the recipe's own record checks, by the pinned functions: steps length and episode structure, stage / difficulty / cap of the schedule, seeds in the
lineage's block and never twice in the chain, amended label check (M143), death-bomb check (M153), swept / own / safe / skip records (M157 / M165 / M168 / M169), inputs175
(M175), m180 (hit-time switch 'new', cap, killers = life transitions). Of a job: SHA256SUMS, window digest-equal, decisions within the stop. Of a chain: first parent =
SAFE-215's pinned sha, every link gated, last model sha = state = manifest. Audit: 219 / 223 / 224 (3 of 3), new inputs sha-equal.
HELD-KEY RULE (supervisor ruling, Cycle 141; m179_held_key.py; added before any M180 training number was read): the strict label check is always reported
(`strict_labels_ok`), next to the held-key record of every phase. Only once an event 'M180 Amendment A' (experiment_plan, parent = an M180 S1 / CP0 measurement event) is
in the ledger does a label that meets the narrow rule pass the label condition; every other condition is unchanged.
Usage: m180_report.py s1 | cp0 [--no-write]     m180_report.py audit --library .. --resource-path .. --work-dir ..
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
sys.path.insert(0, str(HERE))
import m180_moving_labels as t  # noqa: E402
import m179_held_key as hk  # noqa: E402  (the narrow held-key label rule, lane B)

RESULTS, PARENTS, OUT_DIR, PHASE = t.RESULTS, t.PARENTS, t.OUT_DIR, t.PHASE
JOBS = [t.JOBS['train'], t.JOBS['cont1'], t.JOBS['seg2'], 'm180-train-seg2-cont-20261222']      # in order; cont1 = 48600's 232..233 after the wall stop at 231
#                                                                                 (Amendment W1); the last = 48700's 248..251 after the wall stop at 247 (Amendment W2)
LO = t.START0 + 1
GOAL = {'s1': t.SEG1_END, 'cp0': t.HI}
AMEND_A_MARK, CHECKPOINT_MARKS = 'M180 Amendment A', ('M180 S1', 'M180 CP0')
KINDS = ('bomb', 'db', 'difficulty', 'inputs175', 'm180', 'own', 'safe', 'skill', 'skip', 'swept')


def amendment_a(events):
    """Pure. ID of the first 'M180 Amendment A' plan event that names an earlier M180 S1 / CP0 measurement event as a parent, else None."""
    for i, e in enumerate(events):
        if e.get('kind') == 'measurement' and str(e.get('intervention', '')).startswith(CHECKPOINT_MARKS):
            a = hk.amendment_of(events[i + 1:], AMEND_A_MARK, e.get('event_id'))
            if a:
                return a
    return None


def apply_held(phases, held, event):
    """Pure. phases = {j: conditions}: with the amendment and the whole lineage inside the held-key rule, the label condition holds; else unchanged."""
    return {j: dict(x, labels=True) if event and held['ok'] else dict(x) for j, x in phases.items()}


def rj(p):
    return json.loads(pathlib.Path(p).read_text())


def manifest(job):
    return {rel: h for h, _, rel in (x.partition('  ') for x in (pathlib.Path(job) / 'SHA256SUMS').read_text().splitlines() if x.strip())}


def job_dirs(p, goal, results=RESULTS, jobs=None):
    """The committed jobs of lineage p up to the one that reaches index `goal`."""
    out = []
    for j in jobs or JOBS:
        d = pathlib.Path(results) / j / f'train-safe-{p}'
        if (d / 'train' / f'runner_safe_{p}.json').exists():
            out.append(d)
            if int(rj(d / 'train' / f'runner_safe_{p}.json')['chain']['last_completed_index']) >= goal:
                break
    return out


def link_ok(prev, cur, p, cand):
    """The later job resumed from the earlier job's gated checkpoint."""
    a, b = (rj(x / 'train' / f'runner_safe_{p}.json') for x in (prev, cur))
    c = b.get('continuation') or {}
    k = c.get('k')
    h = manifest(prev).get(f'{cand}/resume_model_phase{k}.pt')
    return {'from': prev.parent.name, 'to': cur.parent.name, 'k': k, 'resume_sha256': h,
            'ok': bool(k is not None and int(a['chain']['last_completed_index']) == int(k) and h and h == c.get('resume_model_sha256') == (b.get('parent') or {}).get('sha256')
                       and c.get('from_job', '').endswith(f'{prev.parent.name}/{prev.name}'))}


def check_phase(d, c, p, j, caps, block, kinds=KINDS, hits='new'):
    """Integrity of one committed phase -> (conditions, episodes, statistics)."""
    import numpy as np
    m143, m149, m153, m165, m168, m169 = d.m143, d.m149, d.m153, d.m165, d.m168, d.m169
    r = {k: rj(c / k / f'phase{j}.json') for k in kinds}
    x = m153.load_phase(c, j)
    lab = m143.amended_label_check(x['labels'], x['bomb'], x['steps'], r['skill']['ok'])
    s, dif = m149.scale_sd(j)
    eps = m143.episode_rows(x['steps'])
    ok = {'length': len(x['steps']) == PHASE == sum(n for _, n in eps) == len(np.load(c / 'labels' / f'phase{j}.npz')['v31']),
          'schedule': (r['skill']['stage'], r['skill']['difficulty']) == (s, dif) and r['difficulty'].get('reported') == [dif] and {q['stage'] for q in x['steps']} == {s},
          'cap': r['skill']['max_frames'] == caps[s] and all(n <= caps[s] for _, n in eps), 'seeds': all(block[0] <= e <= block[1] for e, _ in eps),
          'rows': bool(r['skill']['ok']), 'labels': lab['ok'],
          'db': m153.db_phase_check(x['db'], x['bomb'], x['labels'], x['masks'], x['steps'], True)['ok'],
          'swept': bool(r['swept']['ok'] and r['swept']['shield_mismatches'] == 0 and r['swept']['rule']['ok']), 'own': bool(r['own']['ok'] and r['own']['moves'] == m165.OWN),
          'safe': bool(r['safe']['ok'] and r['safe']['weight'] == m168.WEIGHT), 'skip': m169.skip_record_ok(r['skip'], False)}
    if 'inputs175' in kinds:
        ok['inputs175'] = bool(r['inputs175']['ok'])
    if 'm180' in kinds:
        ok['m180'] = bool(r['m180']['ok'] and r['m180']['hits_read'] == hits and (hits == 'old' or r['swept'].get('shield_reads') == 'x[612:630]'))
    st = m165.stats_of(c, j)
    st.update(stage=s, difficulty=dif, label_check=lab, unsafe_drawn=r['safe']['drawn_unsafe_share'], unsafe_greedy=r['safe']['greedy_unsafe_share'], counting=r['safe']['counting'],
              killers=r['inputs175']['killers'] if 'inputs175' in kinds else None, early=(r.get('m180') or {}).get('early'), late=(r.get('m180') or {}).get('late'),
              add_in_norm=((r.get('inputs175') or {}).get('add_in') or {}).get('norm_after'), skip_norm=r['skip'].get('norm_after'))
    return ok, eps, st


def pool_side(rows):
    """Pure. [{'rows', 'alive', 'hits', 'killers'}] -> sums and rates per 1,000 alive decisions."""
    k = {}
    for x in rows:
        for q, n in x['killers'].items():
            k[q] = k.get(q, 0) + n
    al, h = sum(x['alive'] for x in rows), sum(x['hits'] for x in rows)
    return {'rows': sum(x['rows'] for x in rows), 'alive': al, 'hits': h, 'killers': dict(sorted(k.items())), 'hits_per_1000': 1000 * h / al if al else None,
            'laser_per_1000': 1000 * k.get('laser', 0) / al if al else None}


def lineage(d, p, goal, results=RESULTS):
    import m115_late_combo as m115
    cand, js = t.cand(p), job_dirs(p, goal, results)
    if not js:
        return {'pass': False, 'missing': True}
    run = [rj(x / 'train' / f'runner_safe_{p}.json') for x in js]
    c, block = js[-1] / cand, (t.BLOCK180[p], t.BLOCK180[p] + t.WIDTH180 - 1)
    last = int(run[-1]['chain']['last_completed_index'])
    r = {'jobs': [x.parent.name for x in js], 'rc': [rj(x / 'runner_job.json')['rc'] for x in js], 'cpu': [rj(x / 'runner_job.json')['cpu']['model_name'] for x in js],
         'runs': [rj(x / 'runner_job.json')['run']['GITHUB_RUN_ID'] for x in js], 'wall_s': [x['wall_s'] for x in run], 'last_completed_index': last,
         'decisions': sum(int(x['decisions']) for x in run), 'links': [link_ok(a, b, p, cand) for a, b in zip(js, js[1:])]}
    phases, eps, stats = {}, {}, {}
    for j in range(LO, min(goal, last) + 1):
        phases[j], eps[j], stats[j] = check_phase(d, c, p, j, t.CAPS180, block)
    held = hk.held_lineage({j: hk.load_phase(c, j, stats[j]['label_check']) for j in phases})
    r.update(strict_labels_ok=all(x['labels'] for x in phases.values()), held_key=held, amendment_a=amendment_a(t._events()))
    phases = apply_held(phases, held, r['amendment_a'])
    seeds = [e for v in eps.values() for e, _ in v]
    tag = 'cp1' if last == t.HI else 'resume'
    mf, st = c / f'{tag}_model_phase{last}.pt', rj(c / f'{tag}_state_phase{last}.json')
    r['conditions'] = {'complete': last >= goal, 'manifests': all(not m115.check_manifest(x) for x in js), 'windows': all((x.get('window') or {}).get('ok') for x in run),
                       'window_caps': all(x.get('window_caps', True) for x in run), 'first_parent': run[0]['parent']['sha256'] == d.SAFE215_SHA[p], 'links': all(x['ok'] for x in r['links']),
                       'stops': all(int(x['decisions']) <= t.SEG_STOP for x in run), 'phases': len(phases) == goal - LO + 1 and all(all(v.values()) for v in phases.values()),
                       'seeds_once': len(seeds) == len(set(seeds)),
                       'model_sha': hashlib.sha256(mf.read_bytes()).hexdigest() == st['model_sha256'] == manifest(js[-1]).get(f'{cand}/{mf.name}')}
    r.update(failed_phases={str(j): [k for k, v in x.items() if not v] for j, x in phases.items() if not all(x.values())}, episodes=len(seeds), seeds=[min(seeds), max(seeds)] if seeds else None,
             model_sha256=st['model_sha256'], chain_dir=str(c.relative_to(HERE)))
    return dict(r, **{'pass': all(r['conditions'].values())}), stats


def by_blocks(stats, goal):
    """Report only. Per 12 phases (the last block may be short): pooled hits, unsafe shares, before / from frame 10,000."""
    out = {}
    for lo in range(LO, goal + 1, 12):
        js = [j for j in range(lo, min(lo + 11, goal) + 1)]
        xs = [stats[p][j] for p in stats for j in js if j in stats[p]]
        if not xs:
            continue
        al, n = sum(x['alive'] for x in xs), sum(x['counting'] for x in xs)
        out[f'{js[0]}-{js[-1]}'] = {'phases': len(xs), 'alive': al, 'hits': sum(x['hits'] for x in xs), 'hits_per_1000': 1000 * sum(x['hits'] for x in xs) / al,
                                    'unsafe_drawn': sum(x['unsafe_drawn'] * x['counting'] for x in xs) / n, 'unsafe_greedy': sum(x['unsafe_greedy'] * x['counting'] for x in xs) / n,
                                    'early': pool_side([x['early'] for x in xs]), 'late': pool_side([x['late'] for x in xs])}
    return out


def by_stage(stats):
    xs = [x for p in stats for x in stats[p].values()]
    return {f'S{s}': {'early': pool_side([x['early'] for x in xs if x['stage'] == s]), 'late': pool_side([x['late'] for x in xs if x['stage'] == s])} for s in sorted({x['stage'] for x in xs})}


def control(d, goal):
    """Report only: M174's committed chains (old caps, old labels) on the same indices."""
    root = RESULTS / 'm174-train-20261218'
    out = {}
    for lo in range(LO, goal + 1, 12):
        xs = [d.m165.stats_of(root / f'train-safe-{p}' / f'm174_safe_of_{p}', j) for p in PARENTS for j in range(lo, min(lo + 11, goal) + 1)]
        out[f'{lo}-{min(lo + 11, goal)}'] = {k: v for k, v in d.m165.pool(xs).items() if k in ('alive', 'hits', 'hits_per_1000')}
    return out


def audit_ok():
    f = OUT_DIR / 'train' / 'audit' / 'inputs175_compare.json'
    a = {str(p): rj(OUT_DIR / 'train' / 'audit' / f'{p}.json') if (OUT_DIR / 'train' / 'audit' / f'{p}.json').exists() else {'pass': False, 'missing': True} for p in PARENTS}
    c = rj(f) if f.exists() else {}
    return {'per_lineage': {p: x.get('pass') for p, x in a.items()}, 'new_inputs_equal': c, 'pass': all(x.get('pass') is True for x in a.values()) and len(c) == 3 and all(c.values())}


def card(rep, goal):
    files = {}
    for p in PARENTS:
        x = rep['per_lineage'][str(p)]
        man, base = manifest(HERE / pathlib.Path(x['chain_dir']).parent), pathlib.Path(x['chain_dir']).name
        for j in range(LO, goal + 1):
            for rel in (f'labels/phase{j}.npz', f'skill/phase{j}.labels.npz', f'steps/phase{j}.steps.jsonl.gz', f'inputs175/phase{j}.json'):
                files[f"{x['chain_dir']}/{rel}"] = man[f'{base}/{rel}']
    m174 = rj(HERE / 'evidence' / 'm174_second_round_20261218' / 'train' / 'DATASET_CARD.json')
    keep = {k: m174[k] for k in ('schedule', 'executed_moves', 'decisions_per_phase') if k in m174}
    return dict(keep, name='M180 SAFE-M training rollouts and labels', task='M180', created_by='lane A worker', indices=[LO, goal], complete=goal == t.HI, prereg='T-20261128-599',
                parents='SAFE-215 = M169 index-215 models + Adam + skip layer', source='GitHub-hosted runner jobs ' + ', '.join(sorted({j for x in rep['per_lineage'].values() for j in x['jobs']})),
                train_cap_frames={str(k): v for k, v in t.CAPS180.items()}, caps_note='a phase is 25,088 decisions from a fresh episode, so no episode is longer than that',
                inputs="630 values: the recipe's 612 (x[552:570] = swept projectiles + static lasers) + x[612:630] = the final stack's shield first-hit frames (m172.Final)",
                labels={'movement': "v3.1 (Stage 3) / v3-m3 (other stages), replaced by the shield's move on overridden decisions; the shield reads x[612:630]",
                        'skill': "1 exactly on the Bombs the game accepted: M98's rule (on the same shield rows, x[612:630]) and the death-bomb rule"},
                extra_loss='1.0 x L_safe on 64 counting rows of the FIFO; S = moves free for 30 frames by x[612:630] and allowed by the wall mask',
                seeds={str(p): [b, b + t.WIDTH180 - 1] for p, b in t.BLOCK180.items()}, seeds_used={p: x['seeds'] for p, x in rep['per_lineage'].items()},
                decisions=rep['decisions'], excluded='dev 42152-42167, the sealed range, CP1 182632-182679, pipelines 175490-175498, every lane-B block',
                limits=['the 18 appended values use simulator state that is not on screen (QA-20)', 'labels come from a rule-based shield, not from outcomes'], files_sha256=files)


def report(name, write=True):
    d, goal = t.rebind180(), GOAL[name]
    per, stats = {}, {}
    for p in PARENTS:
        x = lineage(d, p, goal)
        per[str(p)], stats[p] = x if isinstance(x, tuple) else (x, {})
    rep = {'task': 'M180', 'checkpoint': name.upper(), 'indices': [LO, goal], 'per_lineage': per, 'audit': audit_ok(), 'decisions': sum(x.get('decisions', 0) for x in per.values())}
    rep['pass_all'] = all(x['pass'] for x in per.values()) and rep['audit']['pass'] and (name == 's1' or goal == t.HI)
    rep['lineages_without_held_key_label'] = [p for p in PARENTS if (per[str(p)].get('held_key') or {}).get('held_key_labels') == 0]
    if all(stats[p] for p in PARENTS):
        rep['report_only'] = {'by_12_phases': by_blocks(stats, goal), 'by_stage': by_stage(stats), 'm174_same_indices': control(d, goal),
                              'add_in_norm': {str(p): stats[p][max(stats[p])]['add_in_norm'] for p in PARENTS}, 'skip_norm': {str(p): stats[p][max(stats[p])]['skip_norm'] for p in PARENTS}}
    if write:
        out = OUT_DIR / 'train'
        t._wj(out / ('train.json' if name == 'cp0' else 's1.json'), rep)
        if all(x['pass'] for x in per.values()):
            t._wj(out / 'DATASET_CARD.json', card(rep, goal))
    print(json.dumps({k: v for k, v in rep.items() if k != 'per_lineage'}, indent=1, default=str))
    print(json.dumps({p: {k: x.get(k) for k in ('pass', 'jobs', 'rc', 'cpu', 'wall_s', 'conditions', 'failed_phases', 'decisions', 'strict_labels_ok', 'amendment_a')} for p, x in per.items()}, indent=1))
    return 0 if rep['pass_all'] else 1


def cmd_audit(a):
    rc = t.rebind180().m157.cmd_audit(a)
    cmp_ = {}
    for p, j in t.m175.m174().AUDIT174.items():
        f = pathlib.Path(a.work_dir) / f'audit_{p}_phase{j}.m175.json'
        c = RESULTS / t.JOBS['train'] / f'train-safe-{p}' / t.cand(p) / 'inputs175' / f'phase{j}.json'
        cmp_[str(p)] = bool(f.exists() and rj(f)['inputs_sha256'] == rj(c)['inputs_sha256'])
    t._wj(OUT_DIR / 'train' / 'audit' / 'inputs175_compare.json', cmp_)
    print(json.dumps({'new_inputs_equal': cmp_}))
    return rc if rc else (0 if all(cmp_.values()) else 1)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    for n in GOAL:
        sub.add_parser(n).add_argument('--no-write', action='store_true')
    s = sub.add_parser('audit')
    for k in ('library', 'resource-path', 'work-dir'):
        s.add_argument(f'--{k}', required=True)
    s.add_argument('--nproc', type=int, default=2)
    a = ap.parse_args(argv)
    return cmd_audit(a) if a.mode == 'audit' else report(a.mode, not a.no_write)


if __name__ == '__main__':
    sys.exit(main())
