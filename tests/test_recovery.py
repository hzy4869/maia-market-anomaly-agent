import json
import unittest
from datetime import timedelta
from pathlib import Path

from maia.earnings import EarningsExtraction, EarningsFigure, compare_earnings, issuer_guidance_candidates
from maia.live import LiveRun
from maia.models import Case, Evidence, RecoveryChoice
from maia.recovery import compare, digest, freeze


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        fixture = Path(__file__).with_name("fixtures") / "earnings_case.json"
        self.case = Case.model_validate_json(fixture.read_text(encoding="utf-8"))
        self.issuer = self.case.evidence[0].model_copy(update={
            "id": "OUTLOOK", "text": "Outlook for the first quarter of fiscal 2027. "
                                    "Revenue is expected to be $43.0 billion, plus or minus 2%.",
        })
        self.case.evidence.append(self.issuer)
        self.preview = Evidence(id="PREVIEW", title="Q1 2027 analyst preview", source="Historical publisher",
                                kind="news", published_at=self.case.event_at - timedelta(days=1),
                                text="For Q1 2027, analysts expect revenue of $44 billion.")

    def checkpoint(self, *, original=None):
        first = {"id": "R1-Q1", "query": "find guidance", "reason": "check", "evidence_ids": [],
                 "tool": "check_earnings_expectation", "metric": "revenue_guidance", "fiscal_period": "Q4 2026",
                 "tool_result": {"status": "missing_data", "checks": [{"metric": "revenue_guidance",
                 "status": "missing_data", "missing": ["estimate"] if original else ["actual", "estimate"]}],
                 "observations": [original] if original else [], "rejected": [] if original else [
                     {"metric": "revenue_guidance", "side": "actual", "reason": "unverified_guidance_period",
                      "evidence_id": "OUTLOOK"}]}}
        observed = ["E1", "OUTLOOK"] if original else ["E1"]
        return freeze({"case": self.case.model_dump(mode="json"), "config": {"model": "stub"},
                       "evidence": [e.model_dump(mode="json") for e in self.case.evidence], "trace": [
            {"node": "validate_event", "evidence_ids": observed},
            {"node": "retrieve", "search_results": [first, {"id": "R1-Q2", "evidence_ids": ["E2"]}]},
            {"node": "conclude", "output": "POST_FAILURE_SENTINEL"},
        ]}, "R1-Q1")

    def test_fork_isolates_prefix_and_repairs_entire_outlook_range(self):
        checkpoint = self.checkpoint()
        prefix_digest = digest(checkpoint.model_dump(mode="json"))
        self.assertEqual([e.id for e in checkpoint.visible], ["E1"])
        model = self.model("check_archived_estimate")
        live = LiveRun("freeze_recovery")
        result = compare(checkpoint, [], model, "Q1 2027", live=live)
        self.assertEqual(prefix_digest, result["checkpoint"])
        self.assertEqual(len(model.views), 1)
        self.assertNotIn("POST_FAILURE_SENTINEL", json.dumps(model.views))
        self.assertNotIn("OUTLOOK", [e["id"] for e in model.views[0]["observed_evidence"]])
        self.assertNotIn("target_period", model.views[0])
        baseline, guided = (result["branches"][key] for key in ("model", "harness"))
        self.assertEqual([baseline["actions_used"], guided["actions_used"]], [1, 1])
        self.assertEqual(baseline["action_status"], "archive_unavailable")
        self.assertEqual(guided["score"]["new_verified_sides"], ["actual"])
        self.assertEqual(guided["score"]["missing_sides"], ["estimate"])
        self.assertEqual(tuple(int(float(guided["observations"][0][k])) for k in ("low", "high")),
                         (42140000000, 43860000000))
        self.assertFalse(guided["score"]["complete_comparison"])
        self.assertEqual([e["node"] for e in live.snapshot(0)["events"] if e["kind"] == "node_started"],
                         ["freeze_recovery", "recovery_model", "recovery_harness"])

    def test_archive_can_complete_comparison_if_actual_already_verified(self):
        figures = issuer_guidance_candidates([self.issuer], "revenue_guidance", "Q1 2027")
        result = compare_earnings(self.case, [self.issuer], EarningsExtraction(figures=figures),
                                  metrics=("revenue_guidance",))
        checkpoint = self.checkpoint(original=result["observations"][0])
        model = self.model("check_archived_estimate")
        result = compare(checkpoint, [self.preview], model, "Q1 2027")
        branch = result["branches"]["harness"]
        self.assertNotIn("PREVIEW", json.dumps(model.views))
        self.assertTrue(branch["score"]["complete_comparison"])
        self.assertTrue(branch["response_reused"])
        self.assertEqual(model.extractions, 1)
        self.assertEqual(branch["observations"], result["branches"]["model"]["observations"])
        self.assertEqual(branch["checks"][0]["status"], "guidance_below_estimate")
        post_event = self.preview.model_copy(update={"updated_at": self.case.event_at})
        with self.assertRaisesRegex(ValueError, "pre-disclosure"):
            compare(checkpoint, [post_event], model, "Q1 2027")

    def test_issuer_verifier_rejects_quoted_point_with_excluded_tolerance(self):
        figure = EarningsFigure(evidence_id="OUTLOOK", side="actual", metric="revenue_guidance",
                                period_quote="Q1 2027", quote="Revenue is expected to be $43.0 billion",
                                label="Revenue", amount="$43.0 billion")
        results = compare_earnings(self.case, [self.issuer], EarningsExtraction(figures=[figure]),
                                   metrics=("revenue_guidance",))
        self.assertEqual(results["rejected"][0]["reason"], "incomplete_guidance_range")

    def model(self, action):
        class Reasoner:
            model = "stub"

            def __init__(self):
                self.usage = []
                self.views = []
                self.extractions = 0

            def choose_recovery(self, view):
                self.views.append(view)
                return RecoveryChoice(action=action, reason="Controlled policy input")

            def extract_earnings(self, case, evidence, **kwargs):
                self.extractions += 1
                return EarningsExtraction(figures=[EarningsFigure(
                    evidence_id=evidence[0].id, side="estimate", metric="revenue_guidance", period_quote="Q1 2027",
                    quote=evidence[0].text, label="revenue", amount="$44 billion",
                )])

        return Reasoner()
