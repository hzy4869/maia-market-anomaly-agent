import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import Mock, patch

from maia.directional_replay import FrozenCommentary, cohort, digest, prepare, score as score_replay
from maia.models import Case, Conclusion, SearchRequest
from maia.quant_data import StudySpec
from maia.trade_signal import issue, issue_pair, score, score_pairs, window


class TradeSignalTests(unittest.TestCase):
    def setUp(self):
        self.before = datetime.fromisoformat("2025-01-28T21:00:00+00:00")
        self.event = self.before + timedelta(minutes=15)
        self.cutoff = self.before + timedelta(days=1)
        self.run_at = self.cutoff + timedelta(minutes=10)
        self.entry, self.exit = window(self.cutoff)
        fixture = Path(__file__).with_name("fixtures") / "earnings_case.json"
        base = Case.model_validate_json(fixture.read_text("utf-8"))
        doc = base.evidence[0].model_copy(update={"published_at": self.event,
            "text": "Fourth quarter total revenue increased and diluted EPS was $1."})
        self.case = base.model_copy(update={"event_at": self.event, "cutoff_at": self.cutoff, "synthetic": False,
            "evidence": [doc], "positive_claim": "total revenue increased", "prices": base.prices.model_copy(update={
                "start_at": self.before, "end_at": self.cutoff, "stock_end": 94, "benchmark_ticker": "SPY"})})
        self.state = {"case": self.case.model_dump(mode="json"), "recorded_at": self.run_at.isoformat(),
                      "evidence": [doc.model_dump(mode="json")]}

    def test_refuses_late_issue_and_future_evidence(self):
        decide = Mock()
        self.assertRaisesRegex(ValueError, "before the next open", issue, self.state, "SPY", decide, lambda: self.entry)
        self.state["evidence"][0]["updated_at"] = self.entry.isoformat()
        self.assertRaisesRegex(ValueError, "outside", issue, self.state, "SPY", decide, lambda: self.run_at)
        decide.assert_not_called()

    def test_missing_attribution_is_flat_and_requires_no_call(self):
        decide = Mock()
        signal = issue(self.state, "SPY", decide, lambda: self.run_at)
        self.assertEqual(signal.decision.side, "flat")
        decide.assert_not_called()

    def test_replay_cap_uses_filing_date_even_when_return_is_unavailable(self):
        spec = StudySpec(universe={"TEST": "SPY"}, start="2025-01-01", end="2025-02-10", holdout_from="2025-01-02")
        before = self.case.model_copy(update={"case_id": "older", "event_at": self.event - timedelta(days=1)})
        rows = [(before, {"signal_at": self.cutoff.isoformat(), "outcome": {"relative_return": .5}}),
                (self.case, {"signal_at": self.cutoff.isoformat(), "outcome": None})]
        with patch("maia.directional_replay.checked_cases", return_value=rows):
            self.assertEqual(cohort({}, spec, 1), rows[1:])
            self.assertRaisesRegex(ValueError, "only 2", cohort, {}, spec, 3)

    def test_frozen_market_lookup_respects_publication_and_revision_times(self):
        base = self.case.evidence[0]
        previews = [base.model_copy(update={"id": id_, "kind": "news", "published_at": when, "updated_at": updated})
                    for id_, when, updated in (("before", self.before, None), ("reaction", self.event, None),
                                               ("revised", self.event, self.entry), ("after", self.entry, None))]
        case = self.case.model_copy(update={"evidence": [base, *previews]})
        tool = FrozenCommentary()
        for time_window, expected in (("pre_event_expectations", "before"), ("reaction", "reaction")):
            request = SearchRequest(query="revenue", reason="test", time_window=time_window)
            found, _ = tool.search(case, request)
            self.assertEqual([item.id for item in found], [expected])

    @patch("maia.trade_signal.decide_attribution")
    def test_direction_and_execution_use_only_audited_input(self, audit):
        self.state.update(outcome={"next_week": "sentinel"}, investigation={}, attribution={
            "semantic_review": {"judgments": [{"pair_id": "P1", "supports_mechanism": True, "reason": "grounded"}]},
            "proposed_assessment": {"candidates": []}})
        audit.return_value = (Conclusion(status="leading", summary="risk", key_gap="future demand", hypothesis_id="H1",
                                         evidence_ids=["E1"]), {"candidates": [{"hypothesis_id": "H1", "mechanism": "risk",
                                         "key_gap": "demand", "matched_pairs": [{"pair_id": "P1"}]}]})
        decide = Mock(return_value={"side": "long", "reason": "temporary", "invalidation": "lower demand", "pair_ids": ["P1"]})
        signal = issue(self.state, "SPY", decide, lambda: self.run_at)
        self.assertNotIn("sentinel", repr(decide.call_args))
        self.assertEqual(signal.decision.side, "long")
        self.assertRaisesRegex(ValueError, "missed", issue, self.state, "SPY", decide,
                               iter([self.run_at, self.entry]).__next__)
        collection = {"version": 1, "spec": {"universe": {"TEST": "SPY"}, "start": "2024-12-01", "end": "2025-02-10",
                      "holdout_from": "2025-01-01"}, "collected_at": (self.exit + timedelta(days=1)).isoformat(),
                      "events": [{"case": self.state["case"], "signal_at": (self.cutoff + timedelta(minutes=30)).isoformat(),
                      "outcome": {"entry_at": self.entry.isoformat(), "exit_at": self.exit.isoformat(), "stock_return": .05,
                                  "benchmark_return": .01, "relative_return": .04}}]}
        self.assertAlmostEqual(score(collection, [signal])["mean_net_per_scored_event"], .038)
        self.assertAlmostEqual(score(collection, [signal])["always_short_same_scored_events"], -.042)
        self.assertRaisesRegex(ValueError, "chronology", score, collection, [signal.model_copy(update={"issued_at": self.entry})])

        self.state["config"] = {"model": "fixed-model", "mode": "deepseek", "input": "company_and_date",
                                "countercheck": True, "tested_attribution": True, "max_rounds": 2,
                                "market_commentary": True}
        reasoner = Mock(model="fixed-model", assess_direction=decide)
        reasoner.assess_filing_direction.return_value = {"side": "short", "reason": "weak outlook",
                                                          "invalidation": "higher guidance", "evidence_ids": ["E1"]}
        pair = issue_pair(self.state, "SPY", reasoner, lambda: self.run_at)
        reasoner.assess_filing_direction.assert_called_once()
        control = reasoner.assess_filing_direction.call_args.args[0]
        treated = decide.call_args.args[0]
        self.assertNotIn("sentinel", repr(control))
        self.assertNotIn("verified_pairs", control)
        self.assertEqual(control["issuer_filing"], treated["issuer_filing"])
        self.assertAlmostEqual(score_pairs(collection, [pair])["mean_maia_minus_filing"], .08)
        with self.assertRaisesRegex(ValueError, "common deadline"):
            score_pairs(collection, [pair.model_copy(update={"filing_issued_at": self.entry})])
        with self.assertRaisesRegex(ValueError, "same DeepSeek model"):
            issue_pair(self.state, "SPY", Mock(model="different"), lambda: self.run_at)
        with self.assertRaisesRegex(ValueError, "common|opening deadline"):
            issue_pair(self.state, "SPY", reasoner, iter([self.run_at, self.run_at, self.entry]).__next__)

        external = self.state["evidence"][0].copy()
        external.update(id="NEWS", kind="news", published_at=self.event.isoformat(), updated_at=self.entry.isoformat())
        with patch("maia.directional_replay.archive_index", return_value={
                (self.case.case_id, self.case.ticker, self.case.event_at): [(None, {"evidence": [external]}, self.case)]}):
            tape = prepare(collection, None)
        self.assertNotIn("relative_return", repr(tape))
        self.assertNotIn("NEWS", repr(tape))
        receipt = {"case_id": self.case.case_id, "tape_digest": digest(tape), "model": pair.model,
                   "filing": pair.filing.model_dump(mode="json"), "maia": pair.maia.decision.model_dump(mode="json"),
                   "historical_external_sources": 0, "search_count": 1, "attribution_status": "leading"}
        self.assertAlmostEqual(score_replay(tape, collection, [receipt])["maia_minus_filing_per_event"], .08)
        with self.assertRaisesRegex(ValueError, "one frozen prediction"):
            score_replay(tape, collection, [])
