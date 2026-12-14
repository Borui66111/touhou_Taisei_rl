"""Append-only, provenance-aware RSI event ledger.

This library validates research process evidence; it does not execute Taisei,
train a policy, judge screenshots, or claim experimental improvement.
Requires only Python 3.11+ stdlib.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import pathlib
import re
import sys

LEVELS = {"L0", "L1", "L2", "L3", "L4"}
KINDS = {"hypothesis", "experiment_plan", "execution", "measurement",
         "diagnosis", "decision", "pivot", "human_review", "checkpoint"}
STATUSES = {"proposed", "running", "succeeded", "failed", "blocked",
            "superseded", "review_required"}
FIELDS = {"event_id", "timestamp_utc", "project", "level", "kind", "status",
          "parent_ids", "hypothesis", "intervention", "expectation",
          "observation", "interpretation", "evidence", "limits",
          "decision", "next_action", "cost", "metrics", "review_required"}
# Initial history includes an optional missing decision field; normalize via this
# only when loading legacy initial seed events, without fabricating outcomes.
OPTIONAL_LEGACY_FIELDS = {"decision"}
# Two immutable, previously committed E5 records omitted the metrics key.
# Only their exact historical identities qualify; new records remain strict.
LEGACY_MISSING_METRICS = {
    "T-20261026-33": ("diagnosis", "succeeded", "2026-10-26T01:15:04Z", ("T-20261026-32",)),
    "T-20261026-34": ("execution", "proposed", "2026-10-26T01:15:04Z", ("T-20261026-33",)),
}
# A previously committed retrospective diagnosis used descriptive non-schema tags.
# Preserve the event bytes; admit ONLY this exact event as a legacy exception.
LEGACY_EVENT_TAGS = {
    "T-20261025-28": ("failure_diagnosis_and_source_fix", "fix_committed_not_rerun"),
}
# A committed Windows-integration event has an out-of-schema kind and a
# retrospective timestamp earlier than its parent. Never rewrite its bytes.
# The exception is bound to exact id, tag, timestamp and parent identity;
# all new events must still use the standard schema and monotonic timestamps.
LEGACY_OUT_OF_ORDER = {
    "T-20261028-55": ("implementation", "succeeded", "2026-10-28T08:00:00Z", ("T-20261028-54",)),
}
LEGACY_EVIDENCE_TYPES = {"source_fix", "test"}
# Preserve historical aliases only for the two precisely identified E5 entries.
LEGACY_EVIDENCE_BY_ID = {
    "T-20261026-33": {"tests"},
    "T-20261026-34": {"request"},
}


def read_ledger(path):
    p = pathlib.Path(path)
    events = []
    if not p.exists():
        return events
    for line_no, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            raise ValueError(f"{p}:{line_no}: blank line in append-only ledger")
        try:
            event = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{p}:{line_no}: invalid JSON") from exc
        if not isinstance(event, dict):
            raise ValueError(f"{p}:{line_no}: event must be an object")
        events.append(event)
    validate(events)
    return events


def validate(events):
    ids = set()
    g2_reviews = set()
    prev_date = None
    if not isinstance(events, list):
        raise ValueError("Ledger must be a list of events")
    for index, e in enumerate(events):
        if not isinstance(e, dict):
            raise ValueError(f"event {index}: not a JSON object")
        missing = FIELDS.difference(e) - OPTIONAL_LEGACY_FIELDS
        legacy_identity = LEGACY_MISSING_METRICS.get(e.get("event_id"))
        legacy_identity_match = (legacy_identity is not None and
                (e.get("kind"), e.get("status"), e.get("timestamp_utc"),
                 tuple(e.get("parent_ids", []))) == legacy_identity)
        if legacy_identity_match:
            missing.discard("metrics")
        if missing:
            raise ValueError(f"event {index}: missing fields: {sorted(missing)}")
        key = e["event_id"]
        if not isinstance(key, str) or not key or key in ids:
            raise ValueError(f"event {index}: missing/duplicate event id")
        known_legacy = (e["event_id"] in LEGACY_EVENT_TAGS
                        and (e["kind"], e["status"]) == LEGACY_EVENT_TAGS[e["event_id"]])
        old_order_identity = LEGACY_OUT_OF_ORDER.get(key)
        old_order_match = (old_order_identity is not None and
                           (e["kind"], e["status"], e["timestamp_utc"],
                            tuple(e["parent_ids"])) == old_order_identity)
        if e["level"] not in LEVELS or (not (known_legacy or old_order_match) and (e["kind"] not in KINDS or e["status"] not in STATUSES)):
            raise ValueError(f"{key}: unknown level/kind/status")
        if e["project"] != "touhou_taisei_rl":
            raise ValueError(f"{key}: unexpected project")
        try:
            d = datetime.fromisoformat(e["timestamp_utc"].replace("Z", "+00:00"))
            if d.utcoffset() is None or d.utcoffset().total_seconds() != 0:
                raise ValueError("not UTC")
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{key}: invalid UTC timestamp") from exc
        if prev_date is not None and d < prev_date and not old_order_match:
            raise ValueError(f"{key}: timestamps must not regress")
        if not isinstance(e["parent_ids"], list) or any(
                p not in ids for p in e["parent_ids"]):
            raise ValueError(f"{key}: unknown/forward parent event")
        for k in ("hypothesis", "intervention", "expectation", "observation",
                  "interpretation", "next_action"):
            if not isinstance(e[k], str) or not e[k].strip():
                raise ValueError(f"{key}: missing meaningful {k}")
        if not isinstance(e["limits"], list) or not isinstance(e["review_required"], bool):
            raise ValueError(f"{key}: invalid limitations/review flag")
        if not isinstance(e["evidence"], list):
            raise ValueError(f"{key}: evidence must be a list")
        for ref in e["evidence"]:
            if (not isinstance(ref, dict)
                    or ref.get("type") not in ({"commit", "workflow", "issue", "source", "branch", "artifact", "report"}
                                                  | (LEGACY_EVIDENCE_TYPES if known_legacy else set())
                                                  | (LEGACY_EVIDENCE_BY_ID.get(key, set()) if legacy_identity_match else set()))
                    or not isinstance(ref.get("url"), str)
                    or not ref["url"].startswith("https://")):
                raise ValueError(f"{key}: malformed evidence reference")
        metrics = e.get("metrics", {})  # Unknown for the two immutable legacy entries.
        if not isinstance(e["cost"], dict) or not isinstance(metrics, dict):
            raise ValueError(f"{key}: cost/metrics must be dictionaries")
        if e["kind"] == "measurement" and e["status"] == "succeeded" and not e["evidence"]:
            raise ValueError(f"{key}: successful measurement without evidence link")
        task = _sealed_task(e)
        if e["kind"] == "human_review" and task and _cites_g2(e):
            g2_reviews.add(task)
        # QA-17/QA-18 (governance G2): every integer anywhere in metrics (incl. numbers in strings and dict keys) is
        # scanned; a sealed seed (43000-43099) is
        # allowed only in a SEALED-<n> task whose G2 human_review event (this one or an earlier one) exists.
        if any(SEALED_LO <= x <= SEALED_HI for x in _all_ints(metrics)) and not (task and task in g2_reviews):
            raise ValueError(f"{key}: sealed final seed in research metrics")
        ids.add(key)
        prev_date = max(prev_date, d) if prev_date is not None else d
    return {"events": len(events), "last_event": events[-1]["event_id"] if events else None}


SEALED_LO, SEALED_HI = 43000, 43099
_SEALED_TASK = re.compile(r"^SEALED-([0-9]+)(?![0-9])")
_TEXT_FIELDS = ("hypothesis", "intervention", "expectation", "observation", "interpretation", "decision",
                "next_action")


def _sealed_task(e):
    """'SEALED-<n>' if the event's intervention starts with it, else None."""
    m = _SEALED_TASK.match(str(e.get("intervention", "")))
    return f"SEALED-{int(m.group(1))}" if m else None


def _cites_g2(e):
    return any(re.search(r"\bG2\b", str(e.get(k, ""))) for k in _TEXT_FIELDS)


# QA-18: seeds written as text. A number inside a string or dict key counts when it is a whole digit run that is not
# glued to a letter, digit or decimal point ("43005", "seed_43005", "s1_43005.report"; not hex "ab43005c"); a written
# range "lo-hi" / "lo..hi" counts when it overlaps the sealed block.
_TEXT_NUM = re.compile(r"(?<![0-9A-Za-z.])([0-9]+)(?![0-9A-Za-z])")
_TEXT_RANGE = re.compile(r"(?<![0-9A-Za-z.])([0-9]+)\s*(?:-|\u2013|\u2014|\.\.)\s*([0-9]+)(?![0-9A-Za-z])")


def _text_ints(s):
    for m in _TEXT_NUM.finditer(s):
        yield int(m.group(1))
    for m in _TEXT_RANGE.finditer(s):
        lo, hi = int(m.group(1)), int(m.group(2))
        if lo <= hi and lo <= SEALED_HI and hi >= SEALED_LO:
            yield max(lo, SEALED_LO)


def _all_ints(x):
    """Every integer at any depth of a metrics object: int values, integral floats, numbers written in strings and in
    dict keys (QA-18), list items; bools excluded."""
    if isinstance(x, bool):
        return
    if isinstance(x, int):
        yield x
    elif isinstance(x, float):
        if x.is_integer():
            yield int(x)
    elif isinstance(x, str):
        yield from _text_ints(x)
    elif isinstance(x, dict):
        for k, v in x.items():
            yield from _all_ints(k)
            yield from _all_ints(v)
    elif isinstance(x, (list, tuple)):
        for v in x:
            yield from _all_ints(v)


def _seed_values(metrics):
    values = []
    for k in ("seed", "training_seed", "eval_seed", "eval_seeds", "training_seeds"):
        v = metrics.get(k)
        if isinstance(v, int) and not isinstance(v, bool):
            values.append(v)
        elif isinstance(v, list):
            values.extend(x for x in v if isinstance(x, int) and not isinstance(x, bool))
    return values


def append_event(path, event):
    """Validate full history and append one canonical JSON object; never rewrite history."""
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    old = read_ledger(path)
    validate(old + [event])
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(event, sort_keys=True, separators=(",", ":")) + "\n")
    return {"new_event": event["event_id"], "total": len(old) + 1}


def summary(events):
    validate(events)
    by_level = {lvl: sum(e["level"] == lvl for e in events) for lvl in sorted(LEVELS)}
    by_status = {status: sum(e["status"] == status for e in events) for status in sorted(STATUSES)}
    # Never collapse successful *engineering* events into learned gameplay progress.
    native_verified = [e for e in events if e["kind"] == "measurement"
                       and e.get("metrics", {}).get("verified_environment") == "native_reexecuted_and_verified"]
    newest = events[-1] if events else None
    pending = [e for e in events if e["status"] in {"proposed", "blocked", "review_required"} or e["review_required"]]
    return {
        "total_events": len(events),
        "levels": by_level, "status_counts": by_status,
        "native_reexecuted_measurements": len(native_verified),
        "latest_event": newest["event_id"] if newest else None,
        "last_recorded_next_action": newest["next_action"] if newest else None,
        "open_research_threads": [{"event_id": e["event_id"], "level": e["level"],
                                   "hypothesis": e["hypothesis"], "next_action": e["next_action"]}
                                  for e in pending],
        "validated_competence_improvement": None,
        "reason": "No comparable, native-reexecuted champion/challenger evidence with provenance is recorded in the initial ledger.",
        "continuous_agenda": True,
        "auto_promotion": False,
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["validate", "summarize", "append"])
    p.add_argument("--ledger", required=True)
    p.add_argument("--event-json", help="new event JSON path for append command")
    p.add_argument("--out", help="optional JSON summary path")
    a = p.parse_args(argv)
    if a.command == "append":
        if not a.event_json:
            p.error("--event-json required to append")
        event = json.loads(pathlib.Path(a.event_json).read_text(encoding="utf-8"))
        result = append_event(a.ledger, event)
    else:
        events = read_ledger(a.ledger)
        result = validate(events) if a.command == "validate" else summary(events)
    rendered = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if a.out:
        path = pathlib.Path(a.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(rendered, encoding="utf-8")
    print(rendered, end="")


if __name__ == "__main__":
    main()
