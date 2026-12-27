#!/usr/bin/env python3
"""M175 CP2 (final): SAFE-L-251 v SAFE-251, policy alone, on fresh seeds -- EVALUATION driver (training: m175_shield_inputs_train.py).

Brief claude/taisei-rsi-worker-brief-20261219.md lane B 4 (= brief -e lane B 4, unchanged) + supervisor Cycle 133 firing text, task 2. Preregistered in
T-20261128-584 (metrics.cp2). Opens only on an unambiguous M175 CP1 (an event 'M175 CP1 ...', kind measurement, status succeeded, metrics.cp1_unambiguous
true) and the passing M175 training report (train.json pass_all and cp1_m175.pass). Committed before CP1 is read.

THIN WRAPPER over lane A's pinned M174 CP2 driver (m174_cp2_eval.py effcfe76..., never edited), which is itself a wrapper over M169's pinned evaluation driver
(m169_safe_eval.py 8ebf80a9...). Its module globals are REBOUND to M175's names, rows, seeds, models and gates (`rebind`), then its own bind() hands them
down. Child = M169's evaluation child, unchanged: policy argmax, native wall mask, skill head unforced under the native skill mask, no shield, no rule,
swept contact test in the 18 time-to-impact inputs, read-only killer record, the skip loader (both models carry the skip layer).
ONE addition, ARM episodes only (`--cand m175_safel251_of_<p>`): M175's two training-time patches, installed exactly as M175's step-0 identity child
(m175_shield_inputs_train.cmd_episode, minus its logits comparison): `hook_swept` (the 18 appended inputs = encoded(m172.Final frames) right after
M157's swept block -> 630 inputs) and, after M169's recorders, `install_model` (add_in on the first layer; the 630-input checkpoint read as trained).
m172 is imported (through the M175 driver) before anything else in every process, as in the training phase child. REF episodes: no patch.
ROWS (prereg T-20261128-584; value = cap if cleared else alive frames; D = ARM - REF genuine clears; R = mean over the rows of the mean-value ratio; three
  lineages; both arms played here): S4H 182552-567 (20,000), S5E 182568-583, S5N 182584-599, S5H 182600-615 (30,000), S6E 182616-631 (40,000): 240 pairs.
CRITERIA (prereg): SUPPORTED iff D >= +16 AND R >= 1.04 AND every clear genuine AND the lowest-seed SAFE-L-251 clear of each row replays digest-equal.
  FALSIFIED iff D <= +2 OR R < 1.00. Else INDETERMINATE. (= M174's final_rule constants, checked by a test.)
MODELS: ARM = M175's committed cp1_model_phase251.pt (the training job, or the continuation job m175-train-cont-20261219 for a lineage continued under
  'M175 Amendment A'); gate: file == state == runner manifest AND the passing training report. REF = lane A's committed M174 SAFE-251 (m174-train-20261218),
  file == state == manifest == the pinned sha below.
STEP 0 (<= 100,000 decisions; Intel): model gates; one committed M169 CP2 episode of SAFE-215 made on an Intel runner (S3H 175374) through the REF path
  (no patch; m172 imported first) equal on every field and row; one S6E pipeline game of SAFE-L-251 (187570, cap 40,000) through the ARM path with the
  independent recomputation of the 18 swept inputs on every call + digest-equal replay; seed scan of 182552-182631 and 187570-187579.
BUDGET: M175 <= 13M, hard 15M in all. `cp2` = 12 shards (stops: an equal share of what the hard stop leaves after the replay reserve); an episode cut by a
  shard stop is played later, unchanged, from what is left (mode `rest`), inside the hard stop; if that is not possible the test is INCOMPLETE.
Modes: episode / replay (children), step0, m175-cp2 / m175-rest (runner entries), shard-stops, seed-scan, collect, recompute.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'my_test'))
sys.path.insert(0, str(HERE))
PIN = {'m174_cp2_eval.py': 'effcfe76f8d67369b03a3cebc217197ce5c84592018b36ec58b3dceb60988f58',
       'm175_shield_inputs_train.py': 'dcd3888fb72a2d202634cec1ba84b266dfd1d76564f68ee3e36877b7e090630f'}
for _f, _h in PIN.items():
    if hashlib.sha256((HERE / _f).read_bytes()).hexdigest() != _h:
        raise SystemExit(f'M175 CP2: the pinned {_f} differs')
import m175_shield_inputs_train as m175  # noqa: E402  (first: m172's Final captures its first-hit functions at import, before any installer)
import m174_cp2_eval as c74  # noqa: E402  (pinned; binds M174's names at import, rebound below)

e69, ev63, ev, fec, read_gz, _wj = c74.e69, c74.ev63, c74.ev, c74.fec, c74.read_gz, c74._wj
TASK_ID, PREREG_MARK, CP1_MARK = 'M175', 'M175 preregistration', 'M175 CP1'
TRAIN_OUT = m175.OUT_DIR
OUT_DIR, RESULTS, PARENTS = TRAIN_OUT / 'cp2', c74.RESULTS, list(c74.PARENTS)
ARM, REF = 'safel251', 'safe251'
WHO = (REF, ARM)
TRAIN_JOBS = ('m175-train-20261219', 'm175-train-cont-20261219', 'm175-train-cont2-20261219')   # continued under Amendment A ends in the second, under A2 in the third
M174_JOB = 'm174-train-20261218'
SAFE251_SHA = {48500: '5e6fa31bd8d8bb41e0ec39ba71f328a81856609b92c06abf59f46d0d782de632',   # m174-train-20261218 runner manifests == states
               48600: '07d48dbd4264c988d3b31333859d44069a76d418974589055a6a777fe8e975f0',
               48700: 'c828dc6b621ed4cdde0faf911ccdfd719567a5484f291672ec75a7ea00cd217b'}
SAFE215_SHA = dict(c74.SAFE215_SHA)
PRIMARY = ('s4h', 's5e', 's5n', 's5h', 's6e')
ROWS = PRIMARY
SD = {'s4h': (4, 3), 's5e': (5, 1), 's5n': (5, 2), 's5h': (5, 3), 's6e': (6, 1), 's3h': (3, 3)}      # s3h: identity only
CAPS = {g: {5: 30_000, 6: 40_000}.get(SD[g][0], 20_000) for g in SD}
SEEDS = {g: list(range(182552 + 16 * i, 182568 + 16 * i)) for i, g in enumerate(PRIMARY)}
PLAYED = {g: WHO for g in ROWS}
SHARDS = {'cp2': 12}
JOBS = {'cp2': 'm175-cp2-20261219', 'rest': 'm175-rest-20261219'}
IDENT = {'ident_safe': ('m169_safe215_of_48600', 's3h', 175374, RESULTS / 'm169-cp2-20261218' / 'cp2-s1' / 'cp2')}      # made on an Intel runner
PIPE = ('s6e', 187570)
SCAN_BLOCKS, LANE = ((182552, 182631), (187570, 187579)), (180000, 189999)
USED = [(182000, 182551), (187530, 187569), (188456, 189355)]                   # lane B: M166 / M169 CP3 / M173 seeds, earlier pipelines, M175 rollouts
REPLAYS = sum(CAPS[g] + 15 for g in PRIMARY)
ME = [sys.executable, str(pathlib.Path(__file__).resolve())]


def cand(p, who):
    return f'm175_{who}_of_{p}'


def arm_chain(p, results=RESULTS):
    """The job dir whose chain holds SAFE-L-251 of lineage p: the continuation job if it delivered index 251, else the training job."""
    for job in reversed(TRAIN_JOBS):
        d = pathlib.Path(results) / job / f'train-safe-{p}'
        if (d / f'm175_safe_of_{p}' / 'cp1_model_phase251.pt').exists():
            return d
    return pathlib.Path(results) / TRAIN_JOBS[0] / f'train-safe-{p}'


def model_path(c):
    w, p = c74.parse(c)
    if w == 'ident_safe':
        return e69.safe_dir(p) / 'cp1_model_phase215.pt'
    if w == REF:
        return RESULTS / M174_JOB / f'train-safe-{p}' / f'm174_safe_of_{p}' / 'cp1_model_phase251.pt'
    return arm_chain(p) / f'm175_safe_of_{p}' / 'cp1_model_phase251.pt'


def training_passed():
    f = TRAIN_OUT / 'train' / 'train.json'
    if not f.exists():
        return False
    t = json.loads(f.read_text())
    return t.get('pass_all') is True and (t.get('cp1_m175') or {}).get('pass') is True


def committed_model_sha(c):
    """file == state == runner manifest; SAFE-215 / SAFE-251 also == the pinned sha; SAFE-L-251 also the passing training report (CP1 PASS)."""
    w, p = c74.parse(c)
    f = model_path(c)
    if not f.exists():
        return None
    j = 215 if w == 'ident_safe' else 251
    h = e69.m149._gated_sha(f, j)
    if h is None or fec.sha256(f) != h:
        return None
    if w == 'ident_safe':
        return h if h == SAFE215_SHA[p] else None
    if w == REF:
        return h if h == SAFE251_SHA[p] else None
    return h if training_passed() else None


def rebind():
    """M175's names on the pinned M174 CP2 module, then its bind() (M163 -> M153 names, M169's recorder hook)."""
    for k, v in dict(TASK_ID=TASK_ID, PREREG_MARK=PREREG_MARK, CP1_MARK=CP1_MARK, TRAIN_OUT=TRAIN_OUT, OUT_DIR=OUT_DIR, ARM=ARM, REF=REF, WHO=WHO,
                     TRAIN_JOB=TRAIN_JOBS[0], SAFE215_SHA=SAFE215_SHA, PRIMARY=PRIMARY, ROWS=ROWS, SD=SD, CAPS=CAPS, SEEDS=SEEDS, PLAYED=PLAYED, SHARDS=SHARDS,
                     JOBS=JOBS, IDENT=IDENT, PIPE=PIPE, SCAN_BLOCKS=SCAN_BLOCKS, LANE_A=LANE, USED=USED, REPLAYS=REPLAYS, ME=ME, cand=cand,
                     model_path=model_path, training_passed=training_passed, committed_model_sha=committed_model_sha).items():
        if not hasattr(c74, k):
            raise SystemExit(f'm174_cp2_eval has no {k}')
        setattr(c74, k, v)
    ev63.AMEND_A_MARK = 'M175 CP2 has no amendment'
    c74.bind()
    if (ev63.TASK_ID, ev63.ARM, ev63.REF, ev63.ME) != (TASK_ID, ARM, REF, ME) or ev.install_window_recorder is not e69.install_recorders:
        raise SystemExit('M175 CP2: unexpected wiring')


rebind()


# ------------------------------------------------------------------ the ARM child (tested: dispatch only)
def is_arm(argv):
    c = argv[argv.index('--cand') + 1]
    return c74.parse(c)[0] == ARM


def install_arm():
    """M175's training-time input + model patches in M169's evaluation child, in the order of M175's step-0 identity child."""
    import m157_swept_inputs as m157
    m175.hook_swept(m157)
    real = ev.install_window_recorder

    def install_recorders(pre):
        real(pre)
        m175.install_model()
    ev.install_window_recorder = install_recorders


def cmd_episode(argv):
    if is_arm(argv):
        install_arm()
    return e69.cmd_episode(argv)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == 'episode':
        return cmd_episode(argv)
    if argv and argv[0] == 'replay':
        return ev63.cmd_replay(argv)
    if argv and argv[0] in ('m175-cp2', 'm175-rest'):
        argv = ['m174-' + argv[0][5:]] + argv[1:]                                # the pinned parser's names; c74.cmd_runner reads only the phase
    return c74.main(argv)


if __name__ == '__main__':
    sys.exit(main())
