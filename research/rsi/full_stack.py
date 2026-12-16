"""M161: the standard stack (std_stack.py) with one more switch, the shield's contact model. No new rule and no copy of one.

  db / hold1 / life5   as in std_stack.py (fe281b1c..., pinned there: M150, M152, M156).
  contact              None   the old shield (exactly std_stack.install),
                       'body' M155's SWEPT+BODY (m155_swept_contact.install_contact),
                       a member of tti_fork_moving_laser ('ltc'): M160's layer on top of 'body' (m160_moving_lasers.install_moving).
ORDER: the contact layer goes between the combined fork and LIFE5, so that LIFE5's own safety test reads the frames the shield plays with, and LIFE5 changes the
move last, as before. With contact None the calls and their order are std_stack.install's.
USE: import this module before the driver's own bind() (it binds M155 / M160 and M156 at import)."""
from __future__ import annotations

import hashlib
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
STD_SHA256 = 'fe281b1cd0f1ede5f9204ec0eb0e91ca5575adbc2b0b62c973808361d07281e3'
if hashlib.sha256((HERE / 'std_stack.py').read_bytes()).hexdigest() != STD_SHA256:
    raise SystemExit('full_stack: the pinned std_stack.py differs')
import m160_moving_lasers as m160  # noqa: E402  (pins m155 / m150 / m121 / the forks)
import std_stack as std  # noqa: E402  (pinned)

m155, m150, m152, m156 = m160.m155, std.m150, std.m152, std.m156
m112, m121, m104, m98, e9, fec = std.m112, std.m121, std.m104, std.m98, std.e9, std.fec
CONTACTS = (None, m155.BODY, m160.MEMBER)


def install(stage, prefix, db=True, hold1=True, life5=True, contact=m155.BODY):
    if contact not in CONTACTS:
        raise ValueError(contact)
    m104.install_stage_obs(stage)
    learned = m112.install_learned(prefix)
    m150.install_db(prefix, bool(db))
    m152.install_hold(prefix, m152.HOLD1 if hold1 else m152.REF, learned)
    m121.install_comb(prefix, True)
    if contact == m155.BODY:
        m155.install_contact(prefix, m155.BODY)
    elif contact is not None:
        m160.install_moving(prefix, contact)
    m156.install_life5(prefix, bool(life5))


def check_contact(r, rows, hits, life_changed):
    """Pure (tested). M155's record check on the rows as the shield left them: at a decision where LIFE5 changed the move, the played move is LIFE5's."""
    after = {int(i): int(a) for i, a, _ in life_changed}                      # decision -> the shield's move before LIFE5
    view = [[q[0], after.get(i, q[1]), *q[2:]] for i, q in enumerate(rows)]
    return m155.check_contact(r, m155.BODY, view, hits)


def attach(eps, db=True, hold1=True, life5=True, contact=m155.BODY):
    """std_stack's record checks + the contact record's (fail closed)."""
    eps = std.attach(eps, db=db, hold1=hold1, life5=life5)
    for x in eps:
        x['switches']['contact'] = contact
        x['contact'] = None
        if contact is None:
            continue
        r = json.loads(pathlib.Path(f"{x['prefix']}.contact.json").read_text())
        bad = check_contact(r, m150._rows(x, 'shield'), [h['step'] for h in x['bomb']['life_losses']], x['life5']['changed'] if x['life5']['enabled'] else [])
        if contact != m155.BODY:
            mv = json.loads(pathlib.Path(f"{x['prefix']}.moving.json").read_text())
            bad += m160.check_moving(mv, contact, r)
            x['moving'] = mv
        if bad:
            raise RuntimeError(f"contact-record integrity failure in {x['prefix']}: {bad}")
        x['contact'] = r
    return eps
