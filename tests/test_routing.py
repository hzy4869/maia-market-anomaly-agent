import unittest
from datetime import timedelta
from pathlib import Path

from maia.models import Case, SearchRequest
from maia.replay import ReplayAction, ReplayTape
from maia.replay_eval import EvidenceTarget
from maia.routing import choose_action, choose_calibrated_action
from maia.routing_audit import compare_schedulers
from maia.routing_calibration import RoutingPrior, case_key, fit_prior, score_prior


def option(id_, tool):
    return id_, SearchRequest(tool=tool, query=id_, reason="Test capability allocation")


class RoutingTests(unittest.TestCase):
    def setUp(self):
        self.menu = [
            option("event", "estimate_abnormal_return"),
            option("earnings", "check_earnings_expectation"),
            option("reaction", "market_commentary"),
            option("peers", "compare_peer_returns"),
        ]

    def test_projects_coverage_at_the_available_budget_and_respects_ties(self):
        selected, decision = choose_action(self.menu, [], 2, nomination="event")
        self.assertEqual(selected, "event")
        gains = {row["action_id"]: row["achievable_gain"] for row in decision["candidates"]}
        self.assertEqual(gains, {"event": 6, "earnings": 6, "peers": 5, "reaction": 4})
        _, decision = choose_action(self.menu, [], 1, nomination="event")
        self.assertEqual(max(row["achievable_gain"] for row in decision["candidates"]), 3)

    def test_outage_does_not_close_the_gap_and_switches_to_a_verifiable_tool(self):
        failed = {"action_id": "earnings", "evidence_ids": [], "tool_result": {"status": "unavailable"}}
        selected, decision = choose_action(self.menu, [failed], 1, nomination="reaction")
        self.assertEqual(selected, "event")
        self.assertEqual(decision["coverage_before"], {})
        self.assertNotIn("earnings", {row["action_id"] for row in decision["candidates"]})

    def test_observed_numeric_evidence_reduces_the_gain_of_overlapping_checks(self):
        compared = {"action_id": "event", "evidence_ids": ["market"], "tool_result": {
            "status": "compared", "selected_model": "market_ols", "models": {"market_ols": {}}
        }}
        selected, decision = choose_action(self.menu, [compared], 1, nomination="peers")
        self.assertEqual(selected, "earnings")
        self.assertEqual(decision["coverage_before"], {"abnormal_move": 3})
        self.assertEqual(next(row for row in decision["candidates"] if row["action_id"] == "peers")
                         ["immediate_gain"], 1)

    def test_issuer_actual_without_estimate_is_only_partial_coverage(self):
        unresolved = {"action_id": "earnings", "evidence_ids": ["filing"], "tool_result": {
            "status": "unresolved", "observations": [{"side": "actual"}]
        }}
        _, decision = choose_action(self.menu, [unresolved], 1)
        self.assertEqual(decision["coverage_before"], {"reported_surprise": 1})

    def test_empirical_frequency_can_keep_a_remaining_slot_for_context(self):
        prior = RoutingPrior.model_validate({
            "training_cases": ["TRAIN"], "training_tapes": ["tape"],
            "outcomes": {
                "check_earnings_expectation:reported_surprise": [
                    {"levels": {"reported_surprise": 1}, "count": 5},
                    {"levels": {}, "count": 1},
                ],
                "market_commentary:reaction_context": [{"levels": {"reaction_context": 1}, "count": 6}],
            },
        })
        event = {"action_id": "event", "evidence_ids": ["market"], "tool_result": {
            "status": "compared", "selected_model": "market_ols", "models": {"market_ols": {}}
        }}
        selected, decision = choose_calibrated_action(self.menu, [event], 1, prior, nomination="earnings")
        scores = {row["action_id"]: row["expected_gain"] for row in decision["candidates"]}
        self.assertEqual(selected, "reaction")
        self.assertEqual(scores["earnings"], 0.375)
        self.assertEqual(scores["reaction"], 0.875)
        self.assertEqual(decision["credited_before"], {"abnormal_move": 3})
        selected, partial = choose_calibrated_action(
            self.menu, [event], 1, prior, credit_partial_earnings=True,
        )
        self.assertEqual(selected, "earnings")
        self.assertEqual(partial["candidates"][0]["expected_gain"], 1.0)

    def test_lookahead_values_a_contingent_second_action(self):
        menu = [option("event", "estimate_abnormal_return"),
                option("fallback", "estimate_abnormal_return"), option("reaction", "market_commentary")]
        prior = RoutingPrior.model_validate({
            "training_cases": ["TRAIN"], "training_tapes": ["tape"],
            "outcomes": {"market_commentary:reaction_context": [{"levels": {"reaction_context": 1}, "count": 2}]},
        })
        first, decision = choose_calibrated_action(menu, [], 2, prior)
        self.assertEqual(first, "event")
        self.assertEqual(decision["candidates"][0]["expected_gain"], 2.625)
        first_row = {"action_id": "event", "evidence_ids": [], "tool_result": {}}
        self.assertEqual(choose_calibrated_action(menu, [first_row], 1, prior)[0], "fallback")
        first_row.update(evidence_ids=["market"], tool_result={
            "status": "compared", "selected_model": "market_ols", "models": {"market_ols": {}},
        })
        self.assertEqual(choose_calibrated_action(menu, [first_row], 1, prior)[0], "reaction")

    def test_fit_separates_partial_verified_and_missing_and_blocks_overlap(self):
        case = Case.model_validate_json(
            (Path(__file__).with_name("fixtures") / "earnings_case.json").read_text(encoding="utf-8")
        )
        request = SearchRequest(tool="check_earnings_expectation", query="Expected EPS", reason="Test")
        tape = ReplayTape(case=case, actions=[
            ReplayAction(id="partial", request=request, evidence=[case.evidence[0]], result={
                "status": "unresolved", "observations": [{"side": "actual"}],
            }),
            ReplayAction(id="empty", request=request, evidence=[], result={"status":"unresolved"}),
        ])
        prior = fit_prior([tape])
        self.assertEqual(prior.training_cases, [case_key(case)])
        self.assertEqual(prior.distribution(request), [({}, 0.5), ({"reported_surprise": 1}, 0.25),
                                                       ({"reported_surprise": 3}, 0.25)])
        with self.assertRaisesRegex(ValueError, "different event"):
            prior.check_unseen(case)
        with self.assertRaisesRegex(ValueError, "repeated event"):
            fit_prior([tape, tape])
        held_out = tape.model_copy(update={"case": case.model_copy(update={"ticker": "OTHER"})})
        diagnostic = score_prior(prior, [held_out])["capabilities"]["check_earnings_expectation:reported_surprise"]
        self.assertEqual(diagnostic["opportunities"], 2)
        self.assertEqual(diagnostic["full_outcomes"], 0)
        self.assertEqual(diagnostic["brier"], 0.0625)
        with self.assertRaisesRegex(ValueError, "different event"):
            score_prior(prior, [tape])

    def test_forward_audit_rejects_lookahead_and_scores_observed_packets(self):
        case = Case.model_validate_json(
            (Path(__file__).with_name("fixtures") / "earnings_case.json").read_text(encoding="utf-8")
        )
        evidence = case.evidence[0]
        tape = ReplayTape(case=case, actions=[ReplayAction(
            id="reaction", request=option("reaction", "market_commentary")[1], evidence=[evidence],
        )])
        targets = [EvidenceTarget(question="Observed article", evidence_ids={evidence.id})]
        same_day = tape.model_copy(update={"case": case.model_copy(update={"ticker": "OTHER"})})
        with self.assertRaisesRegex(ValueError, "cutoff must precede"):
            compare_schedulers([tape], {"heldout": (same_day, targets)}, [1])
        shift = timedelta(days=30)
        later = case.model_copy(update={
            "event_at": case.event_at + shift, "cutoff_at": case.cutoff_at + shift,
            "prices": case.prices.model_copy(update={
                "start_at": case.prices.start_at + shift, "end_at": case.prices.end_at + shift,
            }),
        })
        heldout = ReplayTape(case=later, actions=tape.actions)
        result = compare_schedulers([tape], {"heldout": (heldout, targets)}, [1])
        self.assertEqual(result["training_cutoff"], case.cutoff_at.isoformat())
        self.assertEqual(result["summary"][1]["calibrated"]["acquired"], 1)
        self.assertTrue(all(row["actions"] == ["reaction"] for row in result["runs"]))
