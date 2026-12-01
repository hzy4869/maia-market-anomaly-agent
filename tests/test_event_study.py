import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import numpy as np

from maia.event_study import FIT_DAYS, REFERENCE_DAYS, SELECTION_DAYS, _window, evaluate_event
from maia.graph import build_graph
from maia.investigation_tools import InvestigationTools
from maia.models import Case, Hypothesis, Investigation, SearchRequest
from maia.providers import LocalEvidenceStore
from maia.report import render_event_study, render_report


class EventStudyTests(unittest.TestCase):
    def setUp(self):
        original = Case.model_validate_json(
            (Path(__file__).with_name("fixtures") / "earnings_case.json").read_text(encoding="utf-8")
        )
        start = datetime.fromisoformat("2025-02-26T21:00:00+00:00")
        end = start + timedelta(days=1)
        prices = original.prices.model_copy(update={"start_at": start, "end_at": end, "benchmark_ticker": "SPY"})
        self.case = original.model_copy(update={"ticker": "NVDA", "prices": prices, "cutoff_at": end,
                                                "event_at": start + timedelta(minutes=20)})
        sessions = _window(self.case)
        self.assertEqual(len(sessions), FIT_DAYS + SELECTION_DAYS + REFERENCE_DAYS + 2)
        rng = np.random.default_rng(100)
        market, sector = rng.uniform(-0.02, 0.02, size=(2, len(sessions) - 1))
        stock = 0.0002 + 1.2 * market + 0.5 * sector
        stock[-1] -= 0.04
        self.closes = {
            ticker: dict(zip(sessions, np.r_[100, 100 * np.cumprod(1 + returns)].tolist()))
            for ticker, returns in (("NVDA", stock), ("SPY", market), ("SOXX", sector))
        }

    def test_recovers_two_factors_and_scores_an_unseen_event(self):
        result = evaluate_event(self.case, self.closes, "SOXX")
        self.assertEqual(result["selected_model"], "market_sector_ols")
        spec = result["models"][result["selected_model"]]
        self.assertAlmostEqual(spec["coefficients"]["SPY"], 1.2)
        self.assertAlmostEqual(spec["coefficients"]["SOXX"], 0.5)
        self.assertAlmostEqual(spec["abnormal_return"], -0.04)
        self.assertEqual(spec["historical_lower_tail_count"], 0)
        self.assertEqual(result["reference_window"][-1], result["event_window"][0])

    def test_event_and_future_closes_cannot_change_selection_or_fit(self):
        before = evaluate_event(self.case, self.closes, "SOXX")
        event_day = self.case.prices.end_at.date()
        self.closes["NVDA"][event_day] *= 0.85
        self.closes["NVDA"][event_day + timedelta(days=1)] = 1e5
        after = evaluate_event(self.case, self.closes, "SOXX")
        self.assertEqual(before["selected_model"], after["selected_model"])
        for key in before["models"]:
            self.assertEqual(before["models"][key].get("coefficients"), after["models"][key].get("coefficients"))
            self.assertEqual(before["models"][key]["reference_mae"], after["models"][key]["reference_mae"])
        self.assertNotEqual(before["event_stock_return"], after["event_stock_return"])

    def test_missing_sessions_are_not_bridged_and_sector_can_fall_back(self):
        day = _window(self.case)[10]
        del self.closes["SOXX"][day]
        result = evaluate_event(self.case, self.closes, "SOXX")
        self.assertEqual(set(result["models"]), {"raw_market_adjusted", "market_ols"})
        self.assertEqual(result["missing_sessions"]["SOXX"], [day.isoformat()])
        self.assertIsNone(result["ols_direction_agreement"])
        del self.closes["NVDA"][day]
        self.assertEqual(evaluate_event(self.case, self.closes, "SOXX")["status"], "missing_history")

    def test_equal_weight_peer_factor_excludes_target_and_requires_two_peers(self):
        days = _window(self.case)
        sector_price = np.array(list(self.closes["SOXX"].values()))
        sector_return = sector_price[1:] / sector_price[:-1] - 1
        for ticker, offset in (("AMD", 0.001), ("AVGO", -0.001)):
            series = np.r_[50, 50 * np.cumprod(1 + sector_return + offset)]
            self.closes[ticker] = dict(zip(days, series.tolist()))
        result = evaluate_event(self.case, self.closes, peers=("NVDA", "AMD", "AVGO", "AMD"))
        self.assertEqual(result["peers_used"], ["AMD", "AVGO"])
        self.assertEqual(result["selected_model"], "market_peer_ols")
        self.assertAlmostEqual(result["models"]["market_peer_ols"]["coefficients"]["peer_basket"], 0.5)
        self.assertNotIn("market_peer_ols", evaluate_event(self.case, self.closes, peers=("AMD",))["models"])

    def test_tool_returns_citable_quant_evidence_at_session_close(self):
        with patch("maia.investigation_tools.collect_event_history", return_value=(self.closes, {})):
            evidence, result = InvestigationTools(None, None).estimate_abnormal_return(self.case)
        self.assertEqual(evidence[0].published_at, self.case.prices.end_at)
        self.assertIn("-4.00%", evidence[0].text)
        report = "\n".join(render_event_study(result, "R1-Q1"))
        self.assertIn("Market + sector model (selected)", report)
        self.assertIn("0/60", report)

    def test_reference_window_is_independent_of_pre_event_selection(self):
        before = evaluate_event(self.case, self.closes, "SOXX")
        for day in _window(self.case)[FIT_DAYS + SELECTION_DAYS + 1 : -1 : 2]:
            self.closes["NVDA"][day] *= 1.13
        after = evaluate_event(self.case, self.closes, "SOXX")
        self.assertEqual(before["selected_model"], after["selected_model"])
        key = before["selected_model"]
        self.assertEqual(before["models"][key]["selection_mae"], after["models"][key]["selection_mae"])
        self.assertGreater(after["models"][key]["reference_mae"], before["models"][key]["reference_mae"])

    def test_quant_first_uses_shared_budget_and_passes_result_to_next_decision(self):
        hypothesis = Hypothesis(id="H1", explanation="An unusual move after market adjustment.",
                                support_test="The residual is unusually low.", weaken_test="Residual is typical.")
        filing = self.case.evidence[0].model_copy(update={"published_at": self.case.event_at})
        case = self.case.model_copy(update={"evidence": [filing]})
        seen = []

        class Reasoner:
            def investigate(self, *args):
                return Investigation(hypotheses=[hypothesis])

            def revise(self, *args, search_results, **kwargs):
                seen.append(search_results[0]["tool_result"]["selected_model"])
                return Investigation(hypotheses=[hypothesis], searches=[
                    SearchRequest(query="margin guidance", reason="Check the issuer's operating explanation.",
                                  hypothesis_id="H1", test="support"),
                ])

        reasoner = Reasoner()
        with patch("maia.investigation_tools.collect_event_history", return_value=(self.closes, {})):
            result = build_graph(reasoner, LocalEvidenceStore(), 2, countercheck=False,
                                 tools=InvestigationTools(None, reasoner), tool_policy="quant-first").invoke(
                {"case": case, "investigation": Investigation()}
            )
        self.assertEqual([row["tool"] for row in result["search_results"]],
                         ["estimate_abnormal_return", "local_search"])
        self.assertEqual(seen[0], "market_sector_ols")
        self.assertIn("Quantitative event study", render_report(result))
