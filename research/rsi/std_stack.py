#!/usr/bin/env python3
"""The standard stack as one module: SHORT-143 in the M121 ARM stack + three switchable layers in one episode process.

Brief claude/taisei-rsi-worker-brief-20261217.md, lane A 0 (supervisor Cycle 114). No new rule and no copy of a rule: the layers are the installers of the
pinned drivers, called in the order in which those drivers call them.
  db     M150's death-bomb rule             (m150_death_bomb.install_db;   off = the layer only logs)
  hold1  M152's HOLD1, keep the last Bomb   (m152_hold_bombs.install_hold; off = REF, the layer only logs)
  life5  M156's LIFE5, take an extra life   (m156_life5.install_life5;     off = the layer only logs)
Every switch set writes the same three records (<prefix>.db.json, .hold.json, .life5.json), so that any two sets can be compared decision by decision.

USE IN A DRIVER: `import std_stack as std` BEFORE the driver's own bind() (the import ends with M156's names bound in m139_hard_eval). In the episode child,
after the seed gate: `recs = std.install(stage, prefix, db=..., hold1=..., life5=...)`, then any further layer, then `return m98.cmd_episode(argv)`.
In the loader: `std.attach(eps, db=..., hold1=..., life5=...)` on episodes from m150._load (M112's checks + comb record + model sha) runs the three
drivers' own record checks (fail closed). For the pinned reports pass `std.view(x)` (an episode without its cancelled requests).

IDENTITY TEST (mode `check`, evidence/std_stack_20261217): each switch set that has already been played equals its committed episode on every field and on
every record the committed episode has. One episode each for DB, HOLD1 and LIFE5: the shortest one made on an Intel runner (like for like with this session's
CPU) in which the rule acts (chosen by `find_identities`, recomputed by the check). Committed seeds only; nothing here is counted.
Modes: episode (child, the three identity episodes only), check.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
PIN = {'m150_death_bomb.py': '3cf500432de11b6ae1fe5b895ef8094563ebd3373b2018c698e989972347bd6f',
       'm152_hold_bombs.py': '5565ecfb83377282e320d162d6755b30541185531876a593657521917d1ecd90',
       'm156_life5.py': 'ccea45983b79ae944cae5484d201bf1c0762f3c221bae3cbe4c656f1150f16ef',
       'life5_layer.py': 'bb49346d25c1c7b27dc66967af9edff812fe7976ac18c090d1ce9f969e78b796'}


def check_pins():
    for f, h in PIN.items():
        if hashlib.sha256((HERE / f).read_bytes()).hexdigest() != h:
            raise SystemExit(f'std_stack: the pinned {f} differs')


check_pins()
import m152_hold_bombs as m152  # noqa: E402  (pinned)
import m156_life5 as m156  # noqa: E402  (pinned; pins m150 / m121 / tti_fork_comb; its bind() is the last one)

m150, e9, fec, m145 = m156.m150, m156.e9, m156.fec, m156.m145
m112, m121, m136, m104, m98 = m156.m112, m156.m121, m156.m136, m156.m104, m156.m98
SWITCHES = ('db', 'hold1', 'life5')
STANDARD = dict(db=True, hold1=True, life5=True)
PLAYED = {'db': dict(db=True, hold1=False, life5=False), 'hold1': dict(db=True, hold1=True, life5=False), 'life5': dict(db=True, hold1=False, life5=True)}
BOMB, PARENTS, RESULTS = m150.BOMB, list(m150.PARENTS), m150.RESULTS


# ------------------------------------------------------------------ the composition
def install(stage, prefix, db=True, hold1=True, life5=True):
    """Inside the episode process, after the driver's seed gate: the same calls in the same order as the children of M150, M152 and M156. -> the records."""
    m104.install_stage_obs(stage)
    learned = m112.install_learned(prefix)
    rec = {'learned': learned, 'db': m150.install_db(prefix, bool(db))}
    rec['hold'] = m152.install_hold(prefix, m152.HOLD1 if hold1 else m152.REF, learned)
    rec['comb'] = m121.install_comb(prefix, True)
    rec['life5'] = m156.install_life5(prefix, bool(life5))
    return rec


def attach(eps, db=True, hold1=True, life5=True):
    """The three drivers' record checks (fail closed) on loaded episodes; adds x['db'], x['hold'], x['life5'], x['switches']."""
    eps = m150.with_db(eps, m150.ARM if db else m150.REF)
    eps = m152.with_hold(eps, m152.HOLD1 if hold1 else m152.REF)
    eps = m156.with_life5(eps, m156.ARM if life5 else m156.REF)
    for x in eps:
        x['switches'] = dict(db=bool(db), hold1=bool(hold1), life5=bool(life5))
        x.pop('arm', None)                                                    # the two drivers' arm names; meaningless for a combination
    return eps


view = m152.executed_view


def compare(prefix, ref):
    """Field-wise equality with a committed episode: M136's comparison (report, trace, shield rows, Bombs, learned, stage, comb) and each of the three
    records that the committed episode has."""
    eq = m136.k2_identity_compare(prefix, ref)
    for s in ('db', 'hold', 'life5'):
        a, b = pathlib.Path(f'{prefix}.{s}.json'), pathlib.Path(f'{ref}.{s}.json')
        if b.exists():
            eq[f'{s}_record'] = a.exists() and json.loads(a.read_text()) == json.loads(b.read_text())
    return eq


# ------------------------------------------------------------------ identity test
OUT_DIR = HERE / 'evidence' / 'std_stack_20261217'
TASK_ID, PREREG_MARK = 'STDSTACK', 'STDSTACK has no preregistration: identity episodes only'
CAP20, CAP30 = m150.CAP20, m150.CAP30
STAGES = {'s3h': (3, 3, CAP20, [169221]), 's5n': (5, 2, CAP30, [185106]), 's5l': (5, 4, CAP30, [186207])}
GROUPS = tuple(STAGES)
LIMIT = 80_045                                                                # the worst case of the three episodes
# switch set -> (row, lineage, seed, committed prefix under fanout/results)
IDENTITY = {'db': ('s3h', 48700, 169221, 'm150-cp2-20261216/cp2-s0/cp2/s3h/m150_db_short143_of_48700/bomb/169221'),
            'hold1': ('s5n', 48700, 185106, 'm152-cp1-20261216/cp1-s4/cp1/s5n/m152_hold1_short143_of_48700/bomb/185106'),
            'life5': ('s5l', 48700, 186207, 'm156-cp1-20261216/cp1-s4/cp1/s5l/m156_life5_short143_of_48700/bomb/186207')}
SRC = {'db': (('m150-cp1-20261216', 'm150-cp2-20261216'), 'm150_db_'), 'hold1': (('m152-cp1-20261216', 'm152-cp2-20261216'), 'm152_hold1_'),
       'life5': (('m156-cp1-20261216',), 'm156_life5_')}


def cand(p, who):
    if who not in PLAYED:
        raise ValueError(who)
    return f'stdstack_{who}_short143_of_{p}'


ALL_CANDS = [cand(p, w) for w in PLAYED for p in PARENTS]


def who_of_arm(c):
    for w in PLAYED:
        if str(c).startswith(f'stdstack_{w}_'):
            return w
    raise ValueError(f'not a std_stack candidate: {c}')


def _c150(c):
    who_of_arm(c)
    return m150.cand(e9.lineage_of(c), m150.ARM)


def seed_allowed(a, events=None):
    """The three identity episodes, nothing else."""
    w = who_of_arm(a.cand) if a.cand in ALL_CANDS else None
    if w is None or not a.identity or a.check or a.dev or a.arm != BOMB:
        return False
    g, p, x, _ = IDENTITY[w]
    return (e9.lineage_of(a.cand), int(a.seed), (int(a.stage), int(a.difficulty))) == (p, x, STAGES[g][:2])


def seed_scan():
    raise SystemExit('std_stack claims no seeds')


REBIND = {**m156.REBIND, **dict(TASK_ID=TASK_ID, PREREG_MARK=PREREG_MARK, OUT_DIR=OUT_DIR, STAGES=STAGES, GROUPS=GROUPS, PIPE={}, PIPELINE_SEEDS=[],
                                IDENTITIES={k: (cand(v[1], k), *STAGES[v[0]][:2], v[2]) for k, v in IDENTITY.items()}, CHECKS_LIMIT=LIMIT, JOBS={},
                                ME=[sys.executable, str(pathlib.Path(__file__).resolve())], WHO=tuple(PLAYED), ALL_CANDS=ALL_CANDS, cand=cand,
                                who_of_arm=who_of_arm, model_path=lambda c: m150.model_path(_c150(c)),
                                committed_model_sha=lambda c: m150.committed_model_sha(_c150(c)), seed_allowed=seed_allowed, seed_scan=seed_scan)}


def bind():
    """For this file's own modes only (never called at import)."""
    for k, v in REBIND.items():
        setattr(e9, k, v)
    return e9.bind()


def rule_acted(who, pre):
    """Did the rule under test act in this committed episode (and, for HOLD1, was a request also let through)?"""
    def j(s):
        return json.loads(pathlib.Path(f'{pre}.{s}.json').read_text())
    if who == 'db':
        n = len(j('db')['requests'])
        return n >= 2 and len(j('bomb')['bombs']) > n
    if who == 'hold1':
        h = j('hold')
        return 0 < len(h['cancelled']) < len(h['alive_requests']) and bool(j('db')['requests'])
    r = j('life5')
    return bool(r['changed']) and any(q[6] for q in r['items'])


def find_identities(results=RESULTS):
    """{switch set: prefix} of the shortest committed Intel-made episode in which the rule acts (ties: by path)."""
    out = {}
    for w, (jobs, pre) in SRC.items():
        best = None
        for job in jobs:
            for d in sorted((pathlib.Path(results) / job).iterdir()):
                f = d / 'runner_job.json'
                if not f.exists() or 'Intel' not in json.loads(f.read_text())['cpu']['model_name']:
                    continue
                for b in sorted(d.glob(f'cp*/*/{pre}*/{BOMB}/*.bomb.json')):
                    p = str(b)[:-len('.bomb.json')]
                    key = (int(json.loads(pathlib.Path(f'{p}.json').read_text())['decisions']), str(pathlib.Path(p).relative_to(results)))
                    if (best is None or key < best) and rule_acted(w, p):
                        best = key
        out[w] = best[1]
    return out


def cmd_episode(argv):
    a = m112._ns(argv[1:])
    if a.force_step is not None:
        sys.exit('std_stack: no forced Bomb steps')
    e9.bind()
    g = e9.group_of_sd(a.stage, a.difficulty)
    if g is None:
        sys.exit('std_stack: unknown row')
    m112.apply(g, 'cp1')
    if not m112.seed_allowed(a):
        sys.exit('std_stack episode: seed / model / gate refused')
    install(a.stage, a.out_prefix, **PLAYED[who_of_arm(a.cand)])
    return m98.cmd_episode(argv)


def cmd_check(a):
    m93, out = m112.apply(GROUPS[0], 'cp1'), pathlib.Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    found = find_identities()
    res = {'pins': {f: fec.sha256(HERE / f) for f in PIN}, 'driver': {'std_stack.py': fec.sha256(__file__)}, 'library_sha256': fec.sha256(a.library),
           'cpu': m93.m85_cpu(), 'math_env': {k: os.environ.get(k) for k in ('ATEN_CPU_CAPABILITY', 'MKL_CBWR', 'ONEDNN_MAX_CPU_ISA')},
           'identities_are_the_shortest': found == {w: v[3] for w, v in IDENTITY.items()}, 'found': found}
    if not res['identities_are_the_shortest']:
        sys.exit(f'std_stack: the identity episodes are not the shortest ones: {found}')
    ck, jobs, pre = fec.Checks(m93, out / 'budget.json', LIMIT), [], {}
    for w, (g, p, x, _) in IDENTITY.items():
        pre[w] = out / 'identity' / g / cand(p, w) / BOMB / str(x)
        if not pathlib.Path(f'{pre[w]}.json').exists():
            m112.apply(g, 'cp1')
            cm = m93.episode_cmd(a, cand(p, w), *STAGES[g][:2], x, BOMB, pre[w], identity=True)
            jobs.append(lambda w=w, g=g, cm=cm: ck.run(f'identity_{w}', cm, pre[w], STAGES[g][2] + 15))
    errs = m93.pool_run(jobs, a.nproc)
    if errs:
        sys.exit(f'identity episodes failed: {errs}')
    res['identity'] = {}
    for w, (g, p, x, ref) in IDENTITY.items():
        ep = attach(m150._load(out, 'identity', g, TASK_ID, [cand(p, w)], [x]), **PLAYED[w])[0]
        eq = compare(ep['prefix'], RESULTS / ref)
        res['identity'][w] = {'ref': ref, 'switches': PLAYED[w], 'decisions': ep['ep']['decisions'], 'equal': eq, 'pass': all(eq.values()),
                              'death_bomb_requests': len(ep['db']['requests']), 'cancelled_requests': len(ep['hold']['cancelled']),
                              'actions_changed_by_life5': len(ep['life5']['changed'])}
    res['decisions'] = sum(json.loads((out / 'budget.json').read_text())['charged'].values())
    res['pass'] = all(x['pass'] for x in res['identity'].values())
    (out / 'check.json').write_text(json.dumps(res, indent=1, sort_keys=True, default=str) + '\n')
    print(json.dumps(res, indent=1, default=str))
    return 0 if res['pass'] else 1


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    bind()
    if argv and argv[0] == 'episode':
        return cmd_episode(argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = ap.add_subparsers(dest='mode', required=True).add_parser('check')
    s.add_argument('--library', required=True)
    s.add_argument('--resource-path', required=True)
    s.add_argument('--out-dir', default=str(OUT_DIR))
    s.add_argument('--nproc', type=int, default=2)
    return cmd_check(ap.parse_args(argv))


if __name__ == '__main__':
    sys.exit(main())
