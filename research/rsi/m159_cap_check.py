#!/usr/bin/env python3
"""M159 step 0 (a) (lane B): what happens after frame 30,000? Report only, no hypothesis test.

Brief claude/taisei-rsi-worker-brief-20261217.md, lane B 3 (supervisor Cycle 114). The 21 committed Stage 6 episodes that were alive at the 30,000-frame cap
(M152 CP2 Stage 6 Easy: 9 HOLD1 + 7 DB; M151 Stage 6 Normal: 5 DB) are played again by the same stack and seed with a 40,000-frame cap (cap40.py).
THIN WRAPPER over the pinned M152 driver (m152_hold_bombs.py 5565ecfb..., which pins m150 and through it everything else): its episode child, its hold layer
(REF = DB, logs only; HOLD1), its record checks. Nothing here is forced: the first 30,000 decisions must come out the same by themselves; an episode that does
not is listed as a mismatch, with both CPU models, and left out of the counts of the continuations.
Seeds: the committed ones, on purpose (lane A's 178480-178495, our 186100-186115). Nothing is selected on this. Step 0, so no preregistration is needed.
BUDGET: 21 episodes, worst 21 x 40,015 = 840,315 decisions.
Modes: episode (child), m159-cap (runner entry, --shard i of 3), collect, recompute.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
M152_SHA256 = '5565ecfb83377282e320d162d6755b30541185531876a593657521917d1ecd90'


def check_pins():
    if hashlib.sha256((HERE / 'm152_hold_bombs.py').read_bytes()).hexdigest() != M152_SHA256:
        raise SystemExit('M159: the pinned m152_hold_bombs.py differs')


check_pins()
import cap40  # noqa: E402
import m152_hold_bombs as m152  # noqa: E402  (pinned)

m150, m144, fec, e9, m112, m115 = m152.m150, m152.m144, m152.fec, m152.e9, m152.m112, m152.m115
cap40.install(e9)
TASK_ID, OUT_DIR = 'M159', HERE / 'evidence' / 'm159_stage6_life_20261217'
RESULTS, PARENTS, BOMB, REF, HOLD1 = m152.RESULTS, m152.PARENTS, m152.BOMB, m152.REF, m152.HOLD1
WHO, ROWS = (REF, HOLD1), ('s6e', 's6n')
PREFIX = {REF: 'm159_capdb_short143_of_', HOLD1: 'm159_caphold1_short143_of_'}
# row -> {who: (lineage, seed) alive at frame 30,000 in the committed episodes}; alive_at_cap() recomputes the list
EPISODES = {
    's6e': {REF: [(48500, 178487), (48600, 178480), (48600, 178486), (48700, 178481), (48700, 178486), (48700, 178489), (48700, 178492)],
            HOLD1: [(48500, 178480), (48500, 178481), (48500, 178482), (48500, 178484), (48500, 178485), (48600, 178481), (48600, 178491), (48700, 178481),
                    (48700, 178492)]},
    's6n': {REF: [(48500, 186114), (48700, 186100), (48700, 186103), (48700, 186107), (48700, 186109)]}}
SRC = {'s6e': ('cp2', 'm152-cp2-20261216', {REF: m152.PREFIX[REF], HOLD1: m152.PREFIX[HOLD1]}), 's6n': ('cp1', 'm151-cp1-20261216', {REF: 'm151_db_short143_of_'})}
STAGES = {'s6e': (6, 1, cap40.CAP40, sorted({x for v in EPISODES['s6e'].values() for _, x in v})),
          's6n': (6, 2, cap40.CAP40, sorted({x for v in EPISODES['s6n'].values() for _, x in v}))}
SHARDS, JOB, OLD_CAP = 3, 'm159-cap-20261217', cap40.CAP30
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]
lineage_of = e9.lineage_of


def cand(p, who):
    return f'{PREFIX[who]}{p}'


ALL_CANDS = [cand(p, w) for w in WHO for p in PARENTS]


def who_of_arm(c):
    for w, pre in PREFIX.items():
        if str(c).startswith(pre):
            return w
    raise ValueError(f'not an M159 cap-check candidate: {c}')


def model_path(c):
    return m152.model_path(m152.cand(lineage_of(c), who_of_arm(c)))


def committed_model_sha(c):
    return m152.committed_model_sha(m152.cand(lineage_of(c), who_of_arm(c)))


def epw(g):
    return e9.EPW[STAGES[g][2]]


def seed_allowed(a, events=None):
    g = e9.group_of_sd(a.stage, a.difficulty)
    if int(a.seed) in m144.SEALED or a.arm != BOMB or a.cand not in ALL_CANDS or a.dev or a.identity or a.check or g not in ROWS:
        return False
    return (lineage_of(a.cand), int(a.seed)) in EPISODES[g].get(who_of_arm(a.cand), [])


REBIND = {**m152.REBIND, **dict(TASK_ID=TASK_ID, PREREG_MARK='M159 preregistration', CP1_MARK='M159 CP1', AMEND_A_MARK='M159 Amendment A', OUT_DIR=OUT_DIR,
                                STAGES=STAGES, GROUPS=ROWS, PIPE={}, PIPELINE_SEEDS=[], IDENTITIES={}, CHECKS_LIMIT=0, JOBS={'cap': JOB}, ME=ME, WHO=WHO,
                                ALL_CANDS=ALL_CANDS, cand=cand, who_of_arm=who_of_arm, model_path=model_path, committed_model_sha=committed_model_sha,
                                seed_allowed=seed_allowed)}


def bind():
    for k, v in REBIND.items():
        if not hasattr(e9, k):
            raise SystemExit(f'M159: {k} is not in m139_hard_eval')
        setattr(e9, k, v)
    return e9.bind()


bind()


def run_specs():
    """The 21 episodes, rows and arms mixed over the shards."""
    out = [(g, cand(p, w), STAGES[g][0], STAGES[g][1], x, False, epw(g)) for g in ROWS for w in WHO for p, x in EPISODES[g].get(w, [])]
    return sorted(out, key=lambda s: (s[4] % 10, s[0], s[1]))


def cmd_episode(argv):
    """M152's child (the same calls in the same order) on this module's names."""
    a = m112._ns(argv[1:])
    if a.force_step is not None:
        sys.exit('M159: no forced Bomb steps')
    e9.bind()
    g = e9.group_of_sd(a.stage, a.difficulty)
    if g is None:
        sys.exit('M159: unknown row')
    m112.apply(g, 'cp1')
    if not m112.seed_allowed(a):
        sys.exit('M159 episode: seed / model / gate refused')
    m152.m104.install_stage_obs(a.stage)
    learned = m112.install_learned(a.out_prefix)
    m150.install_db(a.out_prefix, True)
    m152.install_hold(a.out_prefix, who_of_arm(a.cand), learned)
    m152.m121.install_comb(a.out_prefix, True)
    return m152.m98.cmd_episode(argv)


def cmd_runner(a):
    m93 = m112.apply(ROWS[0], 'cp1')
    if any(committed_model_sha(c) is None for c in ALL_CANDS):
        sys.exit('model not committed')
    specs = fec.shard_of(run_specs(), a.shard, SHARDS)
    if int(a.hard_stop) > sum(s[-1] for s in specs):
        sys.exit("per-shard hard stop above this shard's own worst case")
    return fec.run_shard(a, m93, specs, 'cap', int(a.shard))


# ------------------------------------------------------------------ the committed side
def committed(g, who, p, x):
    """(prefix, runner CPU) of the committed episode; its shard's manifest is checked."""
    cp, job, pre = SRC[g]
    hit = [d for d in sorted((pathlib.Path(RESULTS) / job).iterdir()) if (d / cp / g / f'{pre[who]}{p}' / BOMB / f'{x}.json').exists()]
    if len(hit) != 1:
        raise RuntimeError(f'{g} {who} {p} {x}: delivered {len(hit)} times')
    if m115.check_manifest(hit[0]):
        raise RuntimeError(f'manifest mismatch in {hit[0]}')
    return hit[0] / cp / g / f'{pre[who]}{p}' / BOMB / str(x), json.loads((hit[0] / 'runner_job.json').read_text())['cpu']['model_name']


def alive_at_cap():
    """The list EPISODES, recomputed from the committed files (reports only)."""
    out = {}
    for g in ROWS:
        cp, job, pre = SRC[g]
        for w, q in pre.items():
            for f in (pathlib.Path(RESULTS) / job).glob(f'*/{cp}/{g}/{q}*/{BOMB}/*.m97obs.json'):
                s = f.name.split('.')[0]
                if not json.loads((f.parent / f'{s}.json').read_text())['report'].get('cleared') and int(json.loads(f.read_text())['final']['game_over']) == 0:
                    out.setdefault(g, {}).setdefault(w, []).append((lineage_of(f.parent.parent.name), int(s)))
    return {g: {w: sorted(v) for w, v in d.items()} for g, d in out.items()}


def first_mismatch(new, old):
    """Pure (tested). new / old = {'trace', 'shield': rows, 'bombs', 'hits': step lists}; old ended at its cap with n rows. -> None if the first n rows and every
    Bomb and hit before step n are equal, else the first differing decision."""
    n = len(old['trace'])
    d = [i for k in ('trace', 'shield') for i in [fec.first_difference(new[k][:n], old[k])] if i is not None]
    for k in ('bombs', 'hits'):
        a, b = ({int(s) for s in q[k] if int(s) < n} for q in (new, old))
        d += sorted(a ^ b)[:1]
    return min(d) if d else None


def view(pre):
    b = json.loads(pathlib.Path(f'{pre}.bomb.json').read_text())
    return {**{s: m152.m98.read_gz(f'{pre}.{s}.jsonl.gz') for s in ('trace', 'shield')}, 'bombs': [int(x['step']) for x in b['bombs']],
            'hits': [int(x['step']) for x in b['life_losses']]}


def vendor(cpu):
    return 'amd' if 'amd' in str(cpu).lower() else 'intel'


def compute(out_dir):
    od, rows, runners = pathlib.Path(out_dir), [], json.loads((pathlib.Path(out_dir) / 'cap' / 'budget.json').read_text())['runners']
    job_of = {s[:2] + (s[4],): f'cap-s{i}' for i in range(SHARDS) for s in fec.shard_of(run_specs(), i, SHARDS)}
    for g in ROWS:
        for w in WHO:
            for p, x in EPISODES[g].get(w, []):
                ep = m152.with_hold(m150.with_db(m150._load(od, 'cap', g, TASK_ID, [cand(p, w)], [x]), m152.DB), w)[0]
                pre, cpu0 = committed(g, w, p, x)
                cpu1, mm = runners[job_of[(g, cand(p, w), x)]]['cpu'], first_mismatch(view(ep['prefix']), view(pre))
                m112.apply(g, 'cp1')
                won, rep = bool(ep['ep']['report'].get('cleared')), ep['ep']['report']
                rows.append({'row': g, 'arm': w, 'lineage': p, 'seed': x, 'first_mismatch': mm, 'same_vendor': vendor(cpu0) == vendor(cpu1), 'cpus': [cpu0, cpu1],
                             'cleared': won, 'genuine': m112.genuine(ep, g)[0] if won else None, 'frames': int(rep['frames']),
                             'alive_at_cap': bool(not won and int(ep['obs']['final']['game_over']) == 0), 'deaths': int(rep['deaths']),
                             'decisions': int(ep['ep']['decisions'])})
    tab = {}
    for g in ROWS:
        for w in WHO:
            q = [r for r in rows if r['row'] == g and r['arm'] == w]
            if q:
                same = [r for r in q if r['first_mismatch'] is None]
                tab[f'{g}/{w}'] = {'episodes': len(q), 'same_first_30000': len(same), 'genuine_clears': sum(bool(r['genuine']) for r in same),
                                   'clear_frames': sorted(r['frames'] for r in same if r['genuine']), 'alive_at_40000': sum(r['alive_at_cap'] for r in same),
                                   'lost_at': sorted(r['frames'] for r in same if not r['cleared'] and not r['alive_at_cap'])}
    return {'episodes': rows, 'table': tab, 'mismatches': [[r['row'], r['arm'], r['lineage'], r['seed'], r['first_mismatch'], r['same_vendor']] for r in rows
                                                           if r['first_mismatch'] is not None],
            'all_clears_genuine': all(r['genuine'] for r in rows if r['cleared']), 'decisions': sum(r['decisions'] for r in rows),
            'list_recomputed_from_the_committed_files': alive_at_cap() == {g: {w: sorted(v) for w, v in d.items()} for g, d in EPISODES.items()}}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == 'episode':
        return cmd_episode(argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='mode', required=True)
    m150.add_runner_args(sub.add_parser('m159-cap'))
    for name in ('collect', 'recompute'):
        sub.add_parser(name)
    a = ap.parse_args(argv)
    if a.mode == 'm159-cap':
        return cmd_runner(a)
    f = OUT_DIR / 'cap.json'
    if a.mode == 'collect':
        fec.collect_outputs(RESULTS / JOB, 'cap', OUT_DIR / 'cap')
    r = json.loads(json.dumps(compute(OUT_DIR)))
    if a.mode == 'collect':
        f.write_text(json.dumps(r, indent=1, sort_keys=True) + '\n')
    elif r != json.loads(f.read_text()):
        sys.exit('recompute differs')
    print(json.dumps({k: r[k] for k in ('table', 'mismatches', 'all_clears_genuine', 'decisions', 'list_recomputed_from_the_committed_files')}, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
