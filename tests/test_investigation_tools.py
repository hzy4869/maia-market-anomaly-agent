import json
import unittest
from datetime import timedelta
from pathlib import Path
from urllib.parse import parse_qs

import httpx

from maia.earnings import EarningsExtraction, EarningsFigure, compare_earnings
from maia.graph import build_graph
from maia.investigation_tools import InvestigationTools
from maia.models import Case, Evidence, Hypothesis, Investigation, SearchRequest, TestAssessment
from maia.providers import LocalEvidenceStore
from maia.report import render_report


class ToolTests(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).with_name("fixtures") / "earnings_case.json"
        self.case = Case.model_validate_json(path.read_text(encoding="utf-8")).model_copy(update={"ticker": "NVDA"})

    def test_peer_returns_use_same_sessions_and_partial_data(self):
        requests = []

        def quotes(request):
            ticker = request.url.path.rsplit("/", 1)[-1]
            requests.append((ticker, request.url.params))
            closes = {"NVDA": [100, 90], "SOXX": [100, 96], "AMD": [100, 98], "AVGO": [100, 94]}[ticker]
            if ticker == "AVGO":
                closes[1] = None
            prices = self.case.prices
            return httpx.Response(200, json={"chart": {"result": [{
                "meta": {"currency": "USD", "exchangeTimezoneName": "America/New_York"},
                "timestamp": [int(prices.start_at.timestamp()), int(prices.end_at.timestamp())],
                "indicators": {"quote": [{"close": closes}]},
            }]}})

        with httpx.Client(transport=httpx.MockTransport(quotes)) as client:
            items, result = InvestigationTools(client, None).compare_peer_returns(self.case)
        self.assertEqual([ticker for ticker, _ in requests], ["NVDA", "SOXX", "AMD", "AVGO"])
        self.assertEqual(len({str(params) for _, params in requests}), 1)
        self.assertEqual(result["status"], "partial")
        self.assertAlmostEqual(result["stock_minus_sector"], -.06)
        self.assertIsNone(result["stock_minus_peer_median"])
        self.assertEqual(result["missing"], {"AVGO": "missing_session_close"})
        self.assertEqual(items[0].published_at, self.case.prices.end_at)

    def test_transcript_checks_availability_and_never_exports_api_key(self):
        looked_up = []
        published = self.case.event_at + timedelta(hours=1)
        row = {"symbol": "NVDA", "year": 2025, "quarter": 4,
               "content": "CFO: Gross margin will reflect launch costs.\nAnalyst: What is the revenue outlook?",
               "publishedAt": published.isoformat()}

        def fmp(request):
            looked_up.append(parse_qs(request.url.query.decode()))
            return httpx.Response(200, json=[row])

        with httpx.Client(transport=httpx.MockTransport(fmp)) as client:
            tool = InvestigationTools(client, None, fmp_key="example-secret")
            evidence, result = tool.search_earnings_call(self.case, "Q4 2025", "gross margin")
            self.assertEqual(result["status"], "matched")
            self.assertEqual(evidence[0].text, "CFO: Gross margin will reflect launch costs.")
            self.assertEqual(evidence[0].author, "CFO")
            self.assertEqual(evidence[0].published_at, published)
            self.assertNotIn("example-secret", json.dumps(evidence[0].model_dump(mode="json")))
            tool.search_earnings_call(self.case, "Q4 2025", "revenue")
            self.assertEqual(len(looked_up), 1)
            self.assertEqual(looked_up[0]["quarter"], ["4"])
            no_timing = InvestigationTools(client, None, fmp_key="example-secret")
            row.pop("publishedAt")
            self.assertEqual(no_timing.search_earnings_call(self.case, "Q4 2025", "margin")[1]["status"],
                             "unverified_availability")
            row["publishedAt"] = (self.case.cutoff_at + timedelta(minutes=1)).isoformat()
            self.assertEqual(InvestigationTools(client, None, fmp_key="example-secret")
                             .search_earnings_call(self.case, "Q4 2025", "margin")[1]["status"],
                             "outside_event_window")
            self.assertEqual(InvestigationTools(client, None)
                             .search_earnings_call(self.case, "Q4 2025", "margin")[1]["status"], "not_configured")

    def test_transcript_accepts_public_call_date_with_contemporaneous_sec_anchor(self):
        filing = Evidence(
            id="WEBCAST", kind="filing", source="SEC", published_at=self.case.event_at,
            title="NVIDIA earnings release", text="Q4 FY25 results. NVIDIA will hold a conference call today. "
            "The public can attend the live webcast.",
        )
        case = self.case.model_copy(update={"evidence": [filing, *self.case.evidence]})
        row = {"symbol": "NVDA", "year": 2025, "quarter": 4, "date": "2026-10-20 17:00:00",
               "content": "CFO: We expect a different margin next quarter."}
        with httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(200, json=[row]))) as client:
            found, result = InvestigationTools(client, None, fmp_key="test").search_earnings_call(case, "Q4 2025", "margin")
        self.assertEqual(result["status"], "matched")
        self.assertEqual(result["public_call_anchor"], "WEBCAST")
        self.assertEqual(found[1], filing)
        self.assertLess(found[0].published_at, case.cutoff_at)

    def test_public_transcript_fallback_uses_publisher_time_and_validates_quarter(self):
        publisher = "https://www.fool.com/earnings/call-transcripts/test-call/"
        when = self.case.event_at + timedelta(minutes=5)
        title = "Example (NVDA) Q4 2025 Earnings Call Transcript"
        requests = []

        def respond(request):
            requests.append(request)
            if request.method == "POST":
                return httpx.Response(200, json={"results": [{"url": publisher}]})
            self.assertNotIn("Authorization", request.headers)
            html = (f'<meta property="og:title" content="{title}">'
                    f'<meta property="article:published_time" content="{when.isoformat()}">'
                    '<p>Gross margin summary written by an editor.</p><h2>Prepared Remarks:</h2>'
                    '<p>Jane Doe -- Chief Financial Officer</p>'
                    '<p>Our gross margin estimate fell because the supplier changed its production plan.</p>'
                    '<p>John Doe -- Analyst</p><p>What is the new gross margin?</p>')
            return httpx.Response(200, text=html)

        with httpx.Client(transport=httpx.MockTransport(respond)) as client:
            tool = InvestigationTools(client, None, search_key="test")
            self.assertIn("search_earnings_call", tool.catalog(self.case))
            found, output = tool.search_earnings_call(self.case, "Q4 2025", "gross margin supplier")
            self.assertEqual(output["status"], "matched")
            self.assertEqual((found[0].author, found[0].kind, found[0].published_at), ("Jane Doe", "transcript", when))
            self.assertTrue(all("editor" not in item.text for item in found))
            self.assertEqual(found[1].author, "John Doe (analyst)")
            tool.search_earnings_call(self.case, "Q4 2025", "gross margin")
            self.assertEqual(len(requests), 2)
            self.assertEqual(tool.search_earnings_call(self.case, "Q1 2025", "margin")[1]["status"],
                             "no_verified_public_transcript")
            when = self.case.cutoff_at + timedelta(seconds=1)
            self.assertEqual(InvestigationTools(client, None, search_key="test")
                             .search_earnings_call(self.case, "Q4 2025", "margin")[1]["status"],
                             "no_verified_public_transcript")

    def test_missing_forward_measure_schedules_one_call_inside_followup_budget(self):
        filing = self.case.evidence[0].model_copy(update={
            "text": "Q4 2025 results were announced. The outlook has adjusted EBITDA of 67 percent. "
                    "Risks associated with regulation will affect gross margin.",
            "kind": "filing", "published_at": self.case.event_at,
        })
        case = self.case.model_copy(update={"evidence": [filing]})
        article = Evidence(id="NEWS-CALL", kind="news", title="Earnings call highlights", source="Financial press",
                           published_at=case.event_at, text="The CFO guided gross margin down next quarter.")

        class Reasoner:
            def investigate(self, case, evidence, metrics, round_number):
                return Investigation(searches=[
                    SearchRequest(query="Margin reaction", reason="Compare the measures.", tool="market_commentary"),
                    SearchRequest(query="capital expenditure", reason="Check investments.", tool="search_earnings_call",
                                  fiscal_period="Q4 2025"),
                ] if round_number == 0 else [])

        class Commentary:
            def search(self, case, request):
                return [article], []

        class Tools:
            def catalog(self, case):
                return {"search_earnings_call": "Access public remarks."}

            def execute(self, case, request, evidence):
                return [], {"status": "no_verified_public_transcript"}

        result = build_graph(Reasoner(), LocalEvidenceStore(), 2, countercheck=False, commentary=Commentary(),
                             tools=Tools(), tested_attribution=True).invoke({"case": case, "investigation": Investigation()})
        searches = result["search_results"]
        self.assertEqual([row["tool"] for row in searches],
                         ["market_commentary", "search_earnings_call", "search_earnings_call"])
        self.assertEqual(searches[-1]["fiscal_period"], "Q4 2025")
        self.assertIn("NEWS-CALL", searches[-1]["reason"])
        self.assertEqual(result["round"], 1)

    def test_capex_and_margin_guidance_range_compares_to_the_forward_period(self):
        capex = "We expect full-year 2026 capital expenditures of $35-40 billion"
        margin = "We expect non-GAAP gross margin of 70.6%, plus or minus 50 basis points"
        actual = Evidence(id="F", title="Quarterly filing", text=f"{capex}. Q1 2027 outlook. {margin}.",
                          kind="filing", published_at=self.case.event_at, source="Issuer")
        est_capex = "Analysts expect FY 2026 capex of $33 billion"
        est_margin = "Analysts expect Q1 2027 adjusted gross margin of 71.5%"
        estimate = Evidence(id="N", title="Preview", text=f"{est_capex}. {est_margin}.", kind="news",
                            published_at=self.case.event_at - timedelta(days=1), source="Analyst preview")
        examples = [
            ("capex", "actual", "full-year 2026", "capital expenditures", "$35-40 billion", capex),
            ("capex", "estimate", "FY 2026", "capex", "$33 billion", est_capex),
            ("gross_margin", "actual", "Q1 2027", "non-GAAP gross margin", "70.6%, plus or minus 50 basis points", margin),
            ("gross_margin", "estimate", "Q1 2027", "adjusted gross margin", "71.5%", est_margin),
        ]
        figures = [EarningsFigure(evidence_id="F" if side == "actual" else "N",
                                  side=side, metric=metric, period_quote=period, label=label, amount=amount, quote=quote)
                   for metric, side, period, label, amount, quote in examples]
        evidence = [actual, estimate]
        outcome = compare_earnings(self.case, evidence, EarningsExtraction(figures=figures), ("capex", "gross_margin"))
        capex_check, margin_check = outcome["checks"]
        self.assertEqual(outcome["rejected"], [])
        self.assertEqual(capex_check["status"], "guidance_above_estimate")
        self.assertEqual(capex_check["low_minus_estimate"], "2000000000")
        self.assertEqual(margin_check["status"], "guidance_below_estimate")
        self.assertEqual((margin_check["actual"]["low"], margin_check["actual"]["high"]), ("70.1", "71.1"))
        self.assertEqual(margin_check["difference_unit"], "percentage points")
        wrong = compare_earnings(self.case, evidence, EarningsExtraction(figures=figures), ("capex",), "FY 2025")
        self.assertEqual(wrong["checks"][0]["status"], "missing_data")

    def test_paired_gaap_and_adjusted_guidance_retains_shared_tolerance(self):
        quote = "GAAP and non-GAAP gross margins are expected to be 70.6% and 71.0%, respectively, plus or minus 50 basis points"
        filing = Evidence(id="F", kind="filing", source="Issuer", published_at=self.case.event_at,
                          title="Outlook", text=f"Outlook for Q1 FY2027. {quote}.")
        figures = [EarningsFigure(evidence_id="F", side="actual", metric="gross_margin", period_quote="Q1 FY2027",
                                  label="GAAP and non-GAAP gross margins", amount=amount, quote=quote)
                   for amount in ["70.6%", "71.0%"]]
        verified = compare_earnings(self.case, [filing], EarningsExtraction(figures=figures), ("gross_margin",))
        self.assertEqual([(item["basis"], item["low"], item["high"]) for item in verified["observations"]],
                         [("GAAP", "70.1", "71.1"), ("adjusted", "70.5", "71.5")])

    def test_recovers_issuer_range_without_replacing_it_with_prior_guidance(self):
        capex = Evidence(id="CAPEX", kind="filing", source="Issuer", published_at=self.case.event_at,
                         title="Outlook", text="We anticipate our full-year 2026 capital expenditures will be "
                         "in the range of $35-40 billion, increased from our prior range of $30-37 billion.")
        case = self.case.model_copy(update={"evidence": [*self.case.evidence, capex]})
        request = SearchRequest(tool="check_earnings_expectation", query="Check capex",
                                reason="Find the FY range", metric="capex", fiscal_period="FY 2026")

        class EmptyExtraction:
            def extract_earnings(self, *args, **kwargs):
                return EarningsExtraction()

        items, result = InvestigationTools(None, EmptyExtraction()).execute(case, request, [])
        self.assertEqual([item.id for item in items], ["CAPEX"])
        self.assertEqual(result["checks"][0]["missing"], ["estimate"])
        actual = result["observations"][0]
        self.assertEqual((actual["low"], actual["high"]), ("35000000000", "40000000000"))
        self.assertNotIn("prior", actual["quote"])

    def test_reported_revenue_and_forward_revenue_have_distinct_contracts(self):
        actual = Evidence(id="FWD", kind="filing", source="Issuer", published_at=self.case.event_at,
                          title="First Quarter 2026 Results", text="First Quarter 2026 Results. "
                          "Cash flow was $12.5 billion. •Headcount grew. 1 CFO Outlook "
                          "We expect second quarter 2026 total revenue to be in the range of $36.5-39 billion.")
        estimate = Evidence(id="EST", kind="news", source="Analyst preview", title="Q2 2026 outlook",
                            published_at=self.case.event_at - timedelta(days=1),
                            text="Analysts expect Q2 2026 total revenue of $37 billion.")
        case = self.case.model_copy(update={"evidence": [actual, estimate]})
        figure = EarningsFigure(evidence_id="EST", side="estimate", metric="revenue_guidance",
                                period_quote="Q2 2026", label="total revenue", amount="$37 billion",
                                quote=estimate.text)

        class Reasoner:
            def extract_earnings(self, *args, **kwargs):
                return EarningsExtraction(figures=[figure])

        tool = InvestigationTools(None, Reasoner())
        request = SearchRequest(tool="check_earnings_expectation", query="Revenue check", reason="Test outlook",
                                metric="revenue", fiscal_period="Q2 2026")
        self.assertEqual(tool.execute(case, request, [])[1]["status"], "reported_period_mismatch")
        request = request.model_copy(update={"metric": "revenue_guidance"})
        _, result = tool.execute(case, request, [])
        self.assertEqual(result["checks"][0]["status"], "estimate_inside_guidance")
        self.assertEqual(result["checks"][0]["low_minus_estimate"], "-500000000")

    def test_dynamic_policy_switches_tools_after_failure_and_fixed_uses_same_budget(self):
        hypothesis = Hypothesis(id="H1", explanation="Margin surprise or industry moves.",
                                support_test="Peers declined similarly.", weaken_test="Shares diverged from peers.")
        peer = SearchRequest(tool="compare_peer_returns", query="Compare the industry", reason="Check sector moves",
                             hypothesis_id="H1", test="support")
        earnings = SearchRequest(tool="check_earnings_expectation", query="Compare EPS", reason="Check EPS surprise",
                                 hypothesis_id="H1", test="support", metric="eps")
        quotes = self.case.evidence[3].model_copy(update={"id": "PEERS-TEST"})

        class Tools:
            def catalog(self, case):
                return {peer.tool: "", earnings.tool: ""}

            def execute(self, case, request, existing):
                return ([], {"status": "missing_data"}) if request.tool == earnings.tool else (
                    [quotes], {"status": "compared"})

        class Reasoner:
            def investigate(self, *args):
                return Investigation(hypotheses=[hypothesis], searches=[earnings, peer])

            def revise(self, case, evidence, metrics, round_number, previous, new_ids, known, *,
                       critique=False, search_results=(), **kwargs):
                if round_number == 1 and search_results[0]["tool_result"]["status"] == "missing_data":
                    return Investigation(hypotheses=[hypothesis], searches=[peer])
                results = [TestAssessment(search_id=row["id"], result="supports", evidence_ids=[quotes.id],
                                          reason="Same-window returns are comparable.")
                           for row in search_results if row["result"] == "pending"]
                return Investigation(hypotheses=[hypothesis], test_assessments=results)

        results = {}
        for policy in ("fixed", "dynamic"):
            results[policy] = build_graph(Reasoner(), LocalEvidenceStore(), 2, countercheck=False,
                                          tools=Tools(), tool_policy=policy).invoke(
                {"case": self.case, "investigation": Investigation()}
            )
        fixed = results["fixed"]["search_results"]
        adaptive = results["dynamic"]["search_results"]
        self.assertEqual([row["tool"] for row in fixed], [peer.tool, earnings.tool])
        self.assertEqual([row["tool"] for row in adaptive], [earnings.tool, peer.tool])
        self.assertEqual(adaptive[0]["tool_result"]["status"], "missing_data")
        self.assertEqual(adaptive[1]["result"], "supports")
        self.assertIn("Tool outcome: **missing_data**", render_report(results["dynamic"]))
