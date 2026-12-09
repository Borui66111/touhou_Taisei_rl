"""Tests for research event provenance and append-only integrity."""
from __future__ import annotations
import copy
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from ledger import append_event, read_ledger, summary, validate


def event(key="T-TEST-01", parent=None, kind="diagnosis", status="proposed",
          when="2026-10-25T01:00:00Z"):
    return {
        "event_id": key, "timestamp_utc": when,
        "project": "touhou_taisei_rl", "level": "L3", "kind": kind,
        "status": status, "parent_ids": parent or [],
        "hypothesis": "Proposed theory", "intervention": "Small independent change",
        "expectation": "Observable prediction", "observation": "Not yet tested",
        "interpretation": "Unknown", "evidence": [],
        "limits": ["Requires native evidence"], "decision": "Do not promote",
        "next_action": "Run a diagnostic", "review_required": False,
        "metrics": {}, "cost": {"compute_minutes": None, "engineering_minutes": None},
    }


class LedgerTest(unittest.TestCase):
    def test_initial_real_history_validates(self):
        rows = read_ledger(HERE / "events.jsonl")
        self.assertGreaterEqual(len(rows), 9)
        self.assertEqual(len({x["event_id"] for x in rows}), len(rows))

    def test_immutable_event55_out_of_order_exception_is_exact(self):
        rows = read_ledger(HERE / "events.jsonl")
        e = next(row for row in rows if row["event_id"] == "T-20261028-55")
        self.assertEqual((e["kind"], e["status"], e["timestamp_utc"], e["parent_ids"]),
                         ("implementation", "succeeded", "2026-10-28T08:00:00Z", ["T-20261028-54"]))
        # A forged or edited event with the same ID cannot borrow the exception.
        changed = copy.deepcopy(rows)
        bad = next(row for row in changed if row["event_id"] == "T-20261028-55")
        bad["timestamp_utc"] = "2026-10-28T08:00:01Z"
        with self.assertRaisesRegex(ValueError, "unknown level/kind/status"):
            validate(changed)

    def test_implementation_tag_remains_forbidden_for_new_events(self):
        e = event(kind="implementation", status="succeeded")
        with self.assertRaisesRegex(ValueError, "unknown level/kind/status"):
            validate([e])

    def test_linked_append_preserves_old_bytes(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "events.jsonl"
            first = event()
            append_event(p, first)
            old = p.read_bytes()
            append_event(p, event("T-TEST-02", parent=["T-TEST-01"],
                                  when="2026-10-25T01:10:00Z"))
            self.assertTrue(p.read_bytes().startswith(old))
            self.assertEqual(len(read_ledger(p)), 2)

    def test_two_immutable_legacy_events_have_unknown_metrics(self):
        rows = read_ledger(HERE / "events.jsonl")
        legacy = {r["event_id"]: r for r in rows if r["event_id"] in {"T-20261026-33", "T-20261026-34"}}
        self.assertEqual(set(legacy), {"T-20261026-33", "T-20261026-34"})
        self.assertTrue(all("metrics" not in row for row in legacy.values()))
        report = summary(rows)
        self.assertEqual(report["total_events"], len(rows))
        self.assertIsNone(report["validated_competence_improvement"])

    def test_missing_metrics_still_rejected_for_new_events(self):
        e = event()
        e.pop("metrics")
        with self.assertRaisesRegex(ValueError, "missing fields.*metrics"):
            validate([e])

    def test_legacy_exception_requires_exact_identity(self):
        e = event(key="T-20261026-33")
        e.pop("metrics")
        with self.assertRaisesRegex(ValueError, "missing fields.*metrics"):
            validate([e])

    def test_historical_evidence_aliases_rejected_for_new_events(self):
        for tag in ("tests", "request"):
            e = event()
            e["evidence"] = [{"type": tag, "url": "https://example.org/test"}]
            with self.subTest(tag=tag), self.assertRaisesRegex(ValueError, "malformed evidence"):
                validate([e])

    def test_duplicate_rejected(self):
        with self.assertRaisesRegex(ValueError, "duplicate"):
            validate([event(), event()])

    def test_forward_parent_rejected(self):
        with self.assertRaisesRegex(ValueError, "forward"):
            validate([event(parent=["T-FUTURE"])])

    def test_time_cannot_regress(self):
        with self.assertRaisesRegex(ValueError, "regress"):
            validate([event(), event("T-TEST-02", when="2026-10-24T01:00:00Z")])

    def test_sealed_training_or_eval_seed_rejected(self):
        e = event()
        e["metrics"] = {"eval_seeds": [42001, 43099]}
        with self.assertRaisesRegex(ValueError, "sealed"):
            validate([e])

    def test_qa17_sealed_seed_under_any_metrics_key_rejected(self):
        for metrics in ({"eval_block": [43050, 43065]}, {"x": {"y": [1, {"z": 43000}]}}, {"n": 43099}):
            e = event()
            e["metrics"] = metrics
            with self.assertRaisesRegex(ValueError, "sealed"):
                validate([e])
        e = event()
        e["metrics"] = {"n": 42999, "m": [43100], "flag": True}
        validate([e])

    def test_qa17_sealed_task_needs_g2_human_review(self):
        rev = event("T-TEST-01", kind="human_review")
        rev["intervention"] = "SEALED-2 (worker): record the G2 approval"
        rev["observation"] = "User approval quoted (G2)."
        rev["metrics"] = {"sealed_block": [43016, 43031]}
        res = event("T-TEST-02", parent=["T-TEST-01"], kind="measurement", when="2026-10-25T02:00:00Z")
        res["intervention"] = "SEALED-2 result: report-only"
        res["evidence"] = [{"type": "artifact", "url": "https://example.org/x"}]
        res["metrics"] = {"eval_seeds": [43016, 43031], "per_seed": {"43016": {"alive": 9000}}}
        validate([rev, res])                                       # human_review itself + later SEALED-2 event
        alone = copy.deepcopy(res)
        alone["parent_ids"] = []
        with self.assertRaisesRegex(ValueError, "sealed"):
            validate([alone])                                      # no G2 human_review
        other = copy.deepcopy(res)
        other["intervention"] = "SEALED-3 result"
        with self.assertRaisesRegex(ValueError, "sealed"):
            validate([rev, other])                                 # review covers SEALED-2 only
        no_g2 = copy.deepcopy(rev)
        no_g2["observation"] = "approved"
        no_g2["intervention"] = "SEALED-2 (worker): record the approval"
        with self.assertRaisesRegex(ValueError, "sealed"):
            validate([no_g2])
        not_review = copy.deepcopy(rev)
        not_review["kind"] = "diagnosis"
        with self.assertRaisesRegex(ValueError, "sealed"):
            validate([not_review])
        prefix_only = copy.deepcopy(res)
        prefix_only["intervention"] = "SEALED-20 result"
        with self.assertRaisesRegex(ValueError, "sealed"):
            validate([rev, prefix_only])
        late = copy.deepcopy(rev)
        late["event_id"], late["parent_ids"], late["timestamp_utc"] = "T-TEST-03", ["T-TEST-02"], "2026-10-25T03:00:00Z"
        res2 = copy.deepcopy(res)
        res2["parent_ids"] = []
        with self.assertRaisesRegex(ValueError, "sealed"):
            validate([res2, late])                                 # review must come first (or be the event itself)

    def test_qa18_sealed_seed_written_as_text_rejected(self):
        for metrics in ({"per_seed": {"43050": {"won": True}}}, {"eval": "43005"}, {"names": ["seed_43005"]},
                        {"files": ["s1_43007.report.jsonl.gz"]}, {"block": "43000-43015"}, {"block": "42990\u201343010"},
                        {"block": "43000..43015"}, {"x": 43050.0}, {"k": {"run": {"43099": 1}}}):
            e = event()
            e["metrics"] = metrics
            with self.assertRaisesRegex(ValueError, "sealed", msg=str(metrics)):
                validate([e])
        e = event()
        e["metrics"] = {"sha": "ab43005cd43050ef", "date": "2026-12-09", "per_seed": {"42152": 1, "104000": 2},
                        "range": "42152-42167", "frac": "1.43005", "f": 43050.5, "x": "43100", "y": "seed_42999"}
        validate([e])

    def test_qa18_text_seeds_allowed_in_sealed_task_with_g2_review(self):
        rev = event("T-TEST-01", kind="human_review")
        rev["intervention"] = "SEALED-2 (worker): record the G2 approval"
        rev["observation"] = "User approval quoted (G2)."
        rev["metrics"] = {"sealed_block": "43016-43031"}
        res = event("T-TEST-02", parent=["T-TEST-01"], kind="measurement", when="2026-10-25T02:00:00Z")
        res["intervention"] = "SEALED-2 result: report-only"
        res["evidence"] = [{"type": "artifact", "url": "https://example.org/x"}]
        res["metrics"] = {"per_seed": {"43016": {"alive": 9000}}, "files": ["s2_43016"]}
        validate([rev, res])
        alone = copy.deepcopy(res)
        alone["parent_ids"] = []
        with self.assertRaisesRegex(ValueError, "sealed"):
            validate([alone])

    def test_qa17_real_sealed_1_events_still_validate(self):
        events = read_ledger(HERE / "events.jsonl")
        ids = [e["event_id"] for e in events]
        for k in ("T-20261128-183", "T-20261128-184", "T-20261128-185"):
            self.assertIn(k, ids)

    def test_claims_need_evidence(self):
        e = event(kind="measurement", status="succeeded")
        with self.assertRaisesRegex(ValueError, "without evidence"):
            validate([e])

    def test_summary_never_conflates_ci_success_with_game_competence(self):
        a = event(kind="execution", status="succeeded")
        r = summary([a])
        self.assertEqual(r["native_reexecuted_measurements"], 0)
        self.assertIsNone(r["validated_competence_improvement"])
        self.assertTrue(r["continuous_agenda"])
        self.assertFalse(r["auto_promotion"])

    def test_invalid_metrics_no_fabricated_values(self):
        a = event()
        report = summary([a])
        self.assertNotIn("death_free_clear_rate", report)
        self.assertIsNone(report["validated_competence_improvement"])

    def test_correction_requires_new_event(self):
        e0 = event()
        e1 = event("T-TEST-02", parent=["T-TEST-01"],
                   when="2026-10-25T01:10:00Z")
        e1.update(kind="decision", observation="Correct old interpretation by referencing original event")
        self.assertEqual(validate([e0, e1])["events"], 2)


if __name__ == "__main__":
    unittest.main()
