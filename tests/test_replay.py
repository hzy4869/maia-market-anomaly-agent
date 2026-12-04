import unittest
from datetime import timedelta
from pathlib import Path

from maia.graph import build_graph
from maia.models import Case, Hypothesis, Investigation, SearchRequest, TestContrast
from maia.providers import LocalEvidenceStore
from maia.replay import ReplayAction, ReplayTape
from maia.replay_eval import EvidenceTarget, score_run


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.case = Case.model_validate_json(
            (Path(__file__).with_name("fixtures") / "earnings_case.json").read_text(encoding="utf-8")
        )
        self.evidence = self.case.evidence[0].model_copy(update={"id": "FROZEN-EVIDENCE"})
        self.tape = ReplayTape(case=self.case, actions=[
            ReplayAction(id="outage", request=SearchRequest(query="Try the news source", reason="Probe",
                                                           tool="market_commentary"),
                         evidence=[], result={"status": "unavailable", "preview_sources": [{"id": "raw"}]}),
            ReplayAction(id="backup", request=SearchRequest(query="Use the archived results", reason="Fallback"),
                         evidence=[self.evidence]),
        ])
        self.candidates = [
            Hypothesis(id=id_, explanation=explanation, support_test="Explicit numeric change.",
                       weaken_test="Issuer states there was no numeric change.")
            for id_, explanation in (("H1", "Anticipated costs."), ("H2", "Surprise cost lower."))
        ]

    def test_outage_recovery_uses_only_canonical_frozen_actions(self):
        hypotheses = self.candidates

        class Reasoner:
            def plan(self, action):
                return Investigation(hypotheses=hypotheses, searches=[
                    SearchRequest(action_id=action, query="This query is ignored", tool="compare_peer_returns",
                                  reason="Compare the two cost forecasts", hypothesis_id="H1", test="support",
                                  contrast=TestContrast(alternative_hypothesis_id="H2",
                                                        expected_if_primary="Published consensus unchanged",
                                                        expected_if_alternative="Underlying forecast revised lower"))
                ])

            def investigate(self, *args):
                return self.plan("backup")

            def revise(self, *args, search_results, **kwargs):
                return self.plan("backup")

        result = build_graph(Reasoner(), LocalEvidenceStore(), 2, countercheck=False,
                             tool_policy="contrastive", replay=self.tape, replay_first_action="outage").invoke(
            {"case": self.case, "investigation": Investigation()}
        )
        rows = result["search_results"]
        self.assertEqual([row["tool"] for row in rows], ["market_commentary", "local_search"])
        self.assertEqual(rows[1]["query"], "Use the archived results")
        self.assertEqual(rows[1]["evidence_ids"], ["FROZEN-EVIDENCE"])
        state = {
            "config": {"replay_digest": self.tape.digest(), "max_rounds": 2, "tool_policy": "contrastive",
                       "model": "mock", "countercheck": False, "replay_first_action": "outage"},
            "case": self.case.model_dump(mode="json"), "search_results": rows,
            "evidence": [item.model_dump(mode="json") for item in result["evidence"]],
            "conclusion": result["conclusion"].model_dump(mode="json"),
        }
        target = EvidenceTarget(question="Exact expected cost available", evidence_ids={"FROZEN-EVIDENCE"})
        outcome = score_run(self.tape, [target], state)
        self.assertEqual(rows[0]["tool_result"], {"status": "unavailable"})
        self.assertEqual(outcome["first_target_step"], 2)
        self.assertTrue(outcome["recovered_after_outage"])
        self.assertEqual(outcome["attainable_targets"], 1)
        state["evidence"].append(self.evidence.model_copy(update={"id": "unseen"}).model_dump(mode="json"))
        with self.assertRaisesRegex(ValueError, "unexecuted packet"):
            score_run(self.tape, [target], state)
        state["evidence"].pop()
        rows[1]["tool_result"] = {"status": "invented"}
        with self.assertRaisesRegex(ValueError, "Frozen response mismatch"):
            score_run(self.tape, [target], state)

    def test_gap_aware_recovery_overrides_the_model_and_is_auditable(self):
        hypotheses = self.candidates
        tape = ReplayTape(case=self.case, actions=[
            *self.tape.actions,
            ReplayAction(
                id="market", request=SearchRequest(tool="estimate_abnormal_return", query="Event model",
                                                   reason="Verify the move"),
                evidence=[self.evidence],
                result={"status": "compared", "selected_model": "market_ols", "models": {"market_ols": {}}},
            ),
        ])

        class Reasoner:
            def investigate(self, *args):
                return Investigation(hypotheses=hypotheses, searches=[
                    SearchRequest(action_id="backup", query="Try text", reason="Qualitative explanation",
                                  hypothesis_id="H1", test="support")
                ])

            def revise(self, *args, **kwargs):
                return self.investigate()

        result = build_graph(Reasoner(), LocalEvidenceStore(), 2, countercheck=False,
                             tool_policy="gap-aware", replay=tape, replay_first_action="outage").invoke(
            {"case": self.case, "investigation": Investigation()}
        )
        rows = result["search_results"]
        self.assertEqual([row["action_id"] for row in rows], ["outage", "market"])
        self.assertEqual(rows[1]["routing_decision"]["model_nomination"], "backup")
        state = {
            "config": {"replay_digest": tape.digest(), "max_rounds": 2, "tool_policy": "gap-aware",
                       "model": "mock", "countercheck": False, "replay_first_action": "outage"},
            "case": self.case.model_dump(mode="json"), "search_results": rows,
            "evidence": [item.model_dump(mode="json") for item in result["evidence"]],
            "conclusion": result["conclusion"].model_dump(mode="json"),
        }
        target = EvidenceTarget(question="Magnitude of the benchmark-adjusted move",
                                evidence_ids={"FROZEN-EVIDENCE"})
        self.assertTrue(score_run(tape, [target], state)["recovered_after_outage"])
        rows[1]["routing_decision"]["remaining"] = 3
        with self.assertRaisesRegex(ValueError, "decision cannot be reproduced"):
            score_run(tape, [target], state)

    def test_rejects_unavailable_actions_and_identical_contrast_predictions(self):
        hypotheses = self.candidates

        class Reasoner:
            def investigate(self, *args):
                return Investigation(hypotheses=hypotheses, searches=[
                    SearchRequest(action_id=action, query="Choose", reason="Try", hypothesis_id="H1",
                                  test="support", contrast=TestContrast(alternative_hypothesis_id="H2",
                                  expected_if_primary="The same outcome.", expected_if_alternative="the same outcome"))
                    for action in ("invented", "backup")
                ])

        result = build_graph(Reasoner(), LocalEvidenceStore(), 2, countercheck=False,
                             tool_policy="contrastive", replay=self.tape).invoke(
            {"case": self.case, "investigation": Investigation()}
        )
        self.assertEqual(result["search_results"], [])
        self.assertTrue(any("available replay action ID" in issue for issue in result["audit"]["issues"]))
        self.assertTrue(any("distinct predicted outcomes" in issue for issue in result["audit"]["issues"]))

    def test_rejects_future_packets_before_the_model_sees_the_menu(self):
        payload = self.tape.model_dump(mode="python")
        payload["actions"][1]["evidence"][0]["updated_at"] = self.case.cutoff_at + timedelta(seconds=1)
        with self.assertRaisesRegex(ValueError, "outside the case cutoff"):
            ReplayTape.model_validate(payload)
