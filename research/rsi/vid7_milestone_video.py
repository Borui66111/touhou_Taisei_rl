#!/usr/bin/env python3
"""VID-7 (brief claude/taisei-rsi-worker-brief-20261217.md lane A 3; governance G4): milestone-7 video of SHORT-143 lineage 48600 in the DB + LIFE5 stack
(M150's DB stack + M156's rule LIFE5; Bombs allowed) on Stage 5 Hard, 30k cap. Runs only if audit 31 lets M156 count.

Agent and row are pre-chosen by the supervisor (Cycle 114). Seed rule (brief): dev seeds in order from 42152 until the first genuine clear, at most 5 seeds;
none clears -> the longest survival of the five. The dev episodes choose nothing else.
Never fake or reconstruct footage: the pipeline of VID-1..6 (genuine gl33 renderer, Mesa llvmpipe, Xvfb, X11 SDL3; every presented swap captured by the
m5_frame_probe.c probe) is reused; this file rebinds vid6_milestone_video.py's names and adds the LIFE5 record to the comparison.

Steps as in VID-6: record (one dev seed, or --identity = the committed M156 episode 186015), select, replay + compare, verify, tamper, build-probe, render,
encode, finalize, recompute. Highlight: 90 s that END one second after the boss defeat (the brief allows the life pickup or the defeat).
Budget <= 0.15M simulator decisions: a further dev episode is refused if its worst case would break it. Names no sealed seed.
"""
from __future__ import annotations

import json
import pathlib
import sys
from types import SimpleNamespace

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import vid6_milestone_video as v6  # noqa: E402

v5 = v6.v5
TASK_ID, ROW, STAGE, HARD, LINEAGE = 'VID-7', 's5h', 5, 3, 48600
DEV_SEEDS = list(range(42152, 42157))
CAP, DECISION_CAP = 30_000, 150_000
AGENT_NAME, CAND = 'SHORT-143-48600 (DB + LIFE5 stack)', f'm156_life5_short143_of_{LINEAGE}'
M156_SHA256 = 'ccea45983b79ae944cae5484d201bf1c0762f3c221bae3cbe4c656f1150f16ef'
IDENT_SEED = 186015                                                           # the shortest Intel-made M156 episode of this lineage on this row
IDENT_REF = HERE / 'evidence' / 'm156_life5_20261216' / 'cp1' / ROW / CAND / 'bomb' / str(IDENT_SEED)
EVID = HERE / 'evidence' / 'vid7_milestone_video_20261217'
VIDEO_DIR = HERE / 'evidence' / 'videos' / 'G2-7_short143_life5_48600_s5h'
STACK = 'M156 LIFE5 child = M121 ARM stack (S30F + combined fork + M98 rule + learned-request layer) + death-bomb rule + LIFE5'


def m156mod():
    if v6.sha256(HERE / 'm156_life5.py') != M156_SHA256:
        sys.exit('m156_life5.py differs from its pin')
    import m156_life5 as m156
    return SimpleNamespace(model_path=m156.model_path, committed_model_sha=m156.committed_model_sha, e9=m156.e9, m112=m156.m112, cmd_episode=m156.cmd_episode,
                           hit_anatomy=m156.m150.hit_anatomy)


def rebind():
    s = v6.selected()
    if s is None:
        sys.exit('VID-7: no episode selected yet')
    for k, v in dict(TASK_ID=TASK_ID, SEED=s, STAGE=STAGE, HARD=HARD, LINEAGE=LINEAGE, ROW=ROW, AGENT_NAME=AGENT_NAME, CAND=CAND, AGENT_SHA256=v6.AGENT_SHA256,
                     DECISION_CAP=DECISION_CAP, NAME=f'short143_life5_48600_s5h_{s}', LADDER=v6.LADDER).items():
        if not hasattr(v5, k):
            raise SystemExit(f'vid5 has no {k}')
        setattr(v5, k, v)
    return s


for _k, _v in dict(TASK_ID=TASK_ID, ROW=ROW, STAGE=STAGE, EASY=HARD, LINEAGE=LINEAGE, DEV_SEEDS=DEV_SEEDS, CAP=CAP, DECISION_CAP=DECISION_CAP, AGENT_NAME=AGENT_NAME,
                   CAND=CAND, IDENT_SEED=IDENT_SEED, IDENT_REF=IDENT_REF, EVID=EVID, STACK=STACK, m150mod=m156mod, rebind=rebind).items():
    if not hasattr(v6, _k):
        raise SystemExit(f'vid6 has no {_k}')
    setattr(v6, _k, _v)


def budget_ok(used):
    """Room for one more dev episode and its replay (worst case)."""
    return int(used) + 2 * (CAP + 15) <= DECISION_CAP


def used_so_far():
    fs = [f for d in ('identity', 'resim') for f in (EVID / d).glob('*.json') if f.stem.isdigit()]
    return sum(int(json.loads(f.read_text())['decisions']) for f in fs)


def life5_equal():
    a, b = (json.loads(pathlib.Path(f'{x}.life5.json').read_text()) for x in (EVID / 'identity' / str(IDENT_SEED), IDENT_REF))
    return a == b


def life_items(seed):
    """[first step, x, y, last step, collected] of each LIFE item of the rendered episode."""
    r = json.loads((EVID / 'resim' / f'{seed}.life5.json').read_text())
    return [[q[1], q[2], q[3], q[5], q[6]] for q in r['items']], len(r['changed'])


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == 'record' and '--identity' not in argv and not budget_ok(used_so_far()):
        sys.exit(f'VID-7: {used_so_far()} decisions used; one more dev episode and its replay could break the {DECISION_CAP} budget')
    if argv and argv[0] == 'compare':
        rc = v6.cmd_compare(None)
        f = EVID / 'resim' / f'{v6.selected()}.compare.json'
        r = json.loads(f.read_text())
        r['identity']['life5_record'] = life5_equal()
        r['life_items'], r['actions_changed_by_life5'] = life_items(v6.selected())
        r['pass'] = bool(r['pass'] and r['identity']['life5_record'])
        f.write_text(json.dumps(r, indent=2, sort_keys=True) + '\n')
        print(json.dumps({k: r[k] for k in ('pass', 'life_items', 'actions_changed_by_life5')}))
        sys.exit(rc or (0 if r['pass'] else 1))
    return v6.main(argv)


if __name__ == '__main__':
    main()
