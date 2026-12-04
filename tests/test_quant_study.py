import unittest
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from maia.earnings import EarningsFigure
from maia.models import Case, Evidence
from maia.quant_data import DailyHistory, StudySpec, get_outcome, is_financial_release, sessions_between
from maia.quant_features import build_features
from maia.quant_study import evaluate, temporal_split


UTC = timezone.utc


class QuantStudyTests(unittest.TestCase):
    def spec(self, **changes):
        return StudySpec(universe={"TEST": "SPY"}, start=date(2025, 6, 1), end=date(2025, 7, 31),
                         holdout_from=date(2025, 7, 1), **changes)

    def test_fills_after_signal_and_counts_dividend_entitlement(self):
        spec = self.spec(holding_sessions=2)
        sessions = sessions_between(spec.start, spec.end, 2)
        openings = [opened for opened, _ in sessions]
        signal = datetime(2025, 7, 3, 18, tzinfo=UTC)  # Early close, then July 4 holiday.
        first, last = date(2025, 7, 7), date(2025, 7, 8)
        stock = DailyHistory({first: 100}, {last: 101}, {first: 50, last: 1}, set())
        bench = DailyHistory({first: 90}, {last: 90}, {}, set())
        end = datetime(2025, 7, 9, tzinfo=UTC)
        outcome, status = get_outcome(sessions, openings, signal, spec, stock, bench, end)
        self.assertEqual(status, "ready")
        self.assertEqual(outcome["entry_at"], "2025-07-07T13:30:00+00:00")
        self.assertEqual(outcome["exit_at"], "2025-07-08T20:00:00+00:00")
        self.assertAlmostEqual(outcome["relative_return"], .02)
        self.assertEqual(outcome["stock_cash_dividend"], 1)
        split = DailyHistory(stock.opens, stock.closes, stock.dividends, {last})
        self.assertEqual(get_outcome(sessions, openings, signal, spec, split, bench, end),
                         (None, "split_in_holding_window"))

    def test_eligibility_excludes_operating_only_item_2_02(self):
        common = dict(id="F", title="Issuer exhibit", source="SEC EDGAR", kind="filing", published_at=datetime.now(UTC))
        delivery = Evidence(**common, text="Fourth quarter production and deliveries reached a record.")
        earnings = Evidence(**common, text="Fourth quarter total revenue grew and diluted EPS was $1.")
        self.assertFalse(is_financial_release([delivery]))
        self.assertTrue(is_financial_release([earnings]))

    def test_only_verifies_comparable_numbers_available_before_disclosure(self):
        fixture = Path(__file__).with_name("fixtures") / "earnings_case.json"
        case = Case.model_validate_json(fixture.read_text(encoding="utf-8"))
        issuer = case.evidence[0].model_copy(update={"text": "For Q4 FY2026, total revenue was $110 billion."})
        case.evidence[0] = issuer
        preview = Evidence(id="P1", title="Consensus preview Q4 FY2026", kind="news", source="Test publisher",
                           published_at=case.event_at - timedelta(days=1),
                           text="Analysts' consensus for Q4 FY2026 was total revenue of $100 billion.")
        actual = EarningsFigure(evidence_id=issuer.id, side="actual", metric="revenue", period_quote="Q4 FY2026",
                                label="total revenue", quote=issuer.text, amount="$110 billion")
        estimate = EarningsFigure(evidence_id=preview.id, side="estimate", metric="revenue", period_quote="Q4 FY2026",
                                  label="total revenue", quote=preview.text, amount="$100 billion")
        signal = case.cutoff_at + timedelta(minutes=30)
        state = {"recorded_at": signal.isoformat(), "case": case.model_dump(mode="json"),
                 "evidence": [preview.model_dump(mode="json")],
                 "earnings": {"observations": [e.model_dump(mode="json") for e in (actual, estimate)]}}
        features = build_features(case, [("reference", state, case)], signal_at=signal)
        self.assertAlmostEqual(features["values"]["revenue_surprise"], .1)
        self.assertIsNone(features["values"]["guidance_surprise"])
        later = {**state, "recorded_at": (signal + timedelta(seconds=1)).isoformat()}
        rejected = build_features(case, [("later", later, case)], signal_at=signal)
        self.assertIsNone(rejected["values"]["revenue_surprise"])
        self.assertEqual(rejected["archive_issues"][0]["reason"], "archive_recorded_after_signal")
        self.assertAlmostEqual(build_features(case, [("later", later, case)], signal_at=signal,
                                              allow_retrospective=True)["values"]["revenue_surprise"], .1)
        unstamped = {key: value for key, value in state.items() if key != "recorded_at"}
        self.assertIsNone(build_features(case, [("legacy", unstamped, case)],
                                         signal_at=signal)["values"]["revenue_surprise"])
        updated = preview.model_copy(update={"updated_at": case.event_at})
        state["evidence"] = [updated.model_dump(mode="json")]
        self.assertIsNone(build_features(case, [("reference", state, case)], signal_at=signal)["values"]["revenue_surprise"])
        late = case.model_copy(update={"cutoff_at": case.cutoff_at + timedelta(minutes=1)})
        guarded = build_features(case, [("late", state, late)], signal_at=signal)
        self.assertEqual(guarded["archive_issues"][0]["reason"], "archive_cutoff_after_signal_evidence_window")

    def test_purge_split_boundary_and_never_fit_to_test_rows(self):
        spec = self.spec()

        def row(id_, signal, exit_, spread, feature, b=None):
            return {"case_id": id_, "ticker": "TEST", "signal_at": f"{signal}T20:30:00+00:00",
                    "features": {"values": {"stock_reaction": feature, "revenue_surprise": b}, "financial": {},
                                 "agent": None, "eligible_numeric_observations": []},
                    "outcome": {"relative_return": spread, "exit_at": f"{exit_}T20:00:00+00:00"},
                    "outcome_status": "ready"}

        events = [row("one", "2025-06-02", "2025-06-10", -.1, -.06),
                  row("two", "2025-06-03", "2025-06-11", .1, -.13),
                  row("purged", "2025-06-30", "2025-07-03", -.1, -.5, 123),
                  row("test", "2025-07-02", "2025-07-09", -.1, -.08, 456)]
        train, holdout, purged = temporal_split(spec, events)
        self.assertEqual((len(train), len(holdout), purged), (2, 1, ["purged"]))
        result = evaluate(spec, {"collected_at": "2025-08-01T00:00:00+00:00", "coverage": []}, events)
        probabilities = result["predictions"][0]["probabilities"]
        self.assertEqual(probabilities["A"], probabilities["B"])
        self.assertEqual(probabilities["A"], probabilities["C"])
        events[-1]["outcome"]["relative_return"] = .6
        altered = evaluate(spec, {"collected_at": "2025-08-01T00:00:00+00:00", "coverage": []}, events)
        self.assertEqual(probabilities, altered["predictions"][0]["probabilities"])
        events[-1].update(outcome=None, outcome_status="unrealized_horizon")
        unrealized = evaluate(spec, {"collected_at": "2025-08-01T00:00:00+00:00", "coverage": []}, events)
        self.assertEqual(unrealized["status"], "signals_only")
        self.assertEqual(probabilities, unrealized["predictions"][0]["probabilities"])
