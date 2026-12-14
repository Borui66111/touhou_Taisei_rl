#!/usr/bin/env python3
"""H2 (brief 2026-11-29-h): verify-replay checks for a packaged recording build (Windows or Linux).

Runs `taisei --verify-replay` (via m3_replay_gate.verify: TAISEI_SIM_SKIP_DIALOG_WAITS=1, dummy SDL
video/audio, temporary storage) on committed agent replays recorded by the Linux simulator:

  teacher        evidence/m3_replay_render_20261129/e2_risk_teacher.tsr       expect rc 0, no desync
  e7             evidence/m3_replay_render_20261129/e7_dagger_seed48700.tsr   expect rc 0, no desync
  e7_tampered    evidence/m3_replay_render_20261129/e7_tampered_event.tsr     expect rc != 0 (M3 control)
  teacher_tamper one-key tamper of the teacher replay (m3_replay_gate tamper)  expect rc != 0

Reference on the Linux build (lane B, 2026-11-29): 0 / 0 / 1 / 1, both tampers desync at frame 1200.
Writes a JSON summary; exit 0 only if every expectation holds.
"""
import argparse
import hashlib
import json
import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
M3 = HERE / 'evidence' / 'm3_replay_render_20261129'
CASES = [('teacher', M3 / 'e2_risk_teacher.tsr', True), ('e7', M3 / 'e7_dagger_seed48700.tsr', True),
         ('e7_tampered', M3 / 'e7_tampered_event.tsr', False)]
TEACHER_TAMPER_SHA256 = '660201293902afa2bb5a1e72d5384f2176bce396d1bb8c16cc81d67af5853617'


def sha256(p):
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--exe', required=True)
    p.add_argument('--resource-path', required=True)
    p.add_argument('--work-dir', required=True)
    p.add_argument('--out', required=True)
    a = p.parse_args(argv)
    work = pathlib.Path(a.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    gate = [sys.executable, str(HERE / 'm3_replay_gate.py')]
    tamper = work / 'teacher_tampered.tsr'
    t = subprocess.run(gate + ['tamper', '--tsr', str(M3 / 'e2_risk_teacher.tsr'), '--out', str(tamper)],
                       capture_output=True, text=True)
    cases = CASES + [('teacher_tamper', tamper, False)]
    rows, ok = [], t.returncode == 0 and sha256(tamper) == TEACHER_TAMPER_SHA256
    for name, tsr, expect_pass in cases:
        log = work / f'{name}.verify.log'
        r = subprocess.run(gate + ['verify', '--exe', a.exe, '--resource-path', a.resource_path, '--tsr', str(tsr),
                                   '--log-out', str(log)], capture_output=True, text=True)
        try:
            v = json.loads(r.stdout.strip().splitlines()[-1])
        except Exception:  # noqa: BLE001
            v = {'error': (r.stdout + r.stderr)[-1500:]}
        good = (v.get('pass') is True) if expect_pass else (v.get('returncode') not in (None, 0))
        ok &= good
        rows.append({'case': name, 'tsr': str(tsr.name), 'tsr_sha256': sha256(tsr), 'expect_pass': expect_pass,
                     'returncode': v.get('returncode'), 'desync_lines': v.get('desync_lines'), 'ok': good,
                     'log_tail': log.read_text(errors='replace')[-600:] if log.exists() else None,
                     **({'error': v['error']} if 'error' in v else {})})
    out = {'exe': a.exe, 'exe_sha256': sha256(a.exe), 'tamper_step': {'rc': t.returncode, 'stdout': t.stdout[-400:],
                                                                      'stderr': t.stderr[-400:]},
           'cases': rows, 'all_ok': bool(ok)}
    pathlib.Path(a.out).write_text(json.dumps(out, indent=1, sort_keys=True))
    print(json.dumps({'all_ok': out['all_ok'], 'rc': [r['returncode'] for r in rows]}))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
