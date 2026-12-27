#!/usr/bin/env python3
"""M175 Amendment A2 (lane B): a SECOND continuation of an M175 training chain whose Amendment-A continuation stopped again at its wall limit.

Pre-authorised by the supervisor, worker-log NOTE 2026-12-19 08:05 SGT (Cycle 135), carried in brief 20261219-b lane B 3:
  "if a continuation job stops again at its wall limit, launch a second continuation from that continuation chain (its job dir as --chain-root),
   same code and resume gate, per-lineage stop = 128 + phases left x 25,088 + 200,704 (the rebuilt window), provided the M175 total stays <= 15M
   hard; cite this note in its event; launch without waking me."

THIN WRAPPER over m175_continue.py (pinned below by sha; audited DEEP in audit run 36). Nothing is copied and nothing pinned is edited. Only two module
names of m175_continue are rebound in THIS (runner) process:
  * JOB_TRAIN -> m175-train-cont-20261219: `stopped(p)` then reads the stopped CONTINUATION job (its runner record, budget file and gated resume
    checkpoint resume_model_phase<k2>.pt; file == resume state == that job's SHA256SUMS), and `cmd_cont` passes that job dir to `wire_cont`, so
    `prepare_cont` takes the resume state, the labels of 216..k2 and the per-phase outputs of 216..k2 from the continuation chain (which already holds
    the whole chain 216..k2, see Amendment A), and the restore children get `--chain-root <continuation job dir>` (window k2-7..k2, all >= 216, are
    replayed by M175's audit child on that chain).
  * AMEND_MARK -> "M175 Amendment A2": `cmd_cont` only runs for a lineage that the A2 experiment_plan event (parent T-20261128-584) names with this k2
    (the A event, "M175 Amendment A", does not start with this mark, so it can never be taken for A2), and the continuation record carries the A2 mark.
The restore and phase children are m175_continue.py / m175_shield_inputs_train.py, byte for byte (they need neither name).
Modes: m175-cont (runner; same arguments as m175_continue), stops2 (worker: the stopped continuations, k2, charged, the A2 stop).
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
CONT_SHA256 = '146a0425028af048f1faf9947ff5808f771966e7fe4ebc5e6a92abec857c6bf0'   # m175_continue.py @ 4c4ea1fd (= Amendment A's driver_sha256 on the runners)
if hashlib.sha256((HERE / 'm175_continue.py').read_bytes()).hexdigest() != CONT_SHA256:
    raise SystemExit('M175 A2: the pinned m175_continue.py differs')
import m175_continue as c  # noqa: E402

AMEND_MARK2 = 'M175 Amendment A2'
JOB_SRC = c.JOB_CONT                                                            # the stopped (first) continuation
JOB_CONT2 = 'm175-train-cont2-20261219'
AUTH_NOTE = 'supervisor worker-log NOTE 2026-12-19 08:05 SGT (Cycle 135), brief 20261219-b lane B 3'
M175_HARD = 15_000_000


def a2_stop(k2):
    """Pure. The supervisor's A2 per-lineage stop after index k2: 128 + phases left x 25,088 + the rebuilt window 200,704."""
    if not c.START0 + 1 <= k2 < c.HI:
        raise ValueError(f'a second continuation starts after an index in 216..250, not {k2}')
    return 128 + (c.HI - k2) * c.PHASE + c.WINDOW


def total_ok(used, a2_stops, hard=M175_HARD):
    """Pure. M175's worst-case total after the A2 launches (decisions already charged + every A2 stop) against the 15M hard stop."""
    tot = int(used) + sum(int(x) for x in a2_stops)
    return {'used': int(used), 'a2_stops': sum(int(x) for x in a2_stops), 'worst_case_total': tot, 'hard': hard, 'ok': tot <= hard}


def wire():
    c.JOB_TRAIN = JOB_SRC
    c.AMEND_MARK = AMEND_MARK2
    return c


def cmd_stops2():
    wire()
    out = {}
    for p in c.PARENTS:
        try:
            st = c.stopped(p)
        except FileNotFoundError as e:
            out[str(p)] = {'missing': str(e)}
            continue
        if st is not None:
            st['a2_stop'] = a2_stop(st['k'])
            st['a2_needed'] = c.needed(st['k'])
        out[str(p)] = st
    print(json.dumps(out, indent=1, default=str))
    return 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ['stops2']:
        return cmd_stops2()
    if argv[:1] != ['m175-cont']:
        sys.exit('m175_continue_a2: modes m175-cont, stops2')
    wire()
    return c.main(argv)


if __name__ == '__main__':
    sys.exit(main())
