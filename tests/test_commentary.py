import json
import unittest
from pathlib import Path

import httpx

from maia.commentary import MarketCommentarySearch, _reaction_excerpt
from maia.graph import build_graph
from maia.models import Case, Hypothesis, Investigation, SearchRequest
from maia.providers import LocalEvidenceStore
from maia.report import render_report


class MarketCommentaryTests(unittest.TestCase):
    def setUp(self):
        self.case = Case.model_validate_json(
            (Path(__file__).with_name("fixtures") / "earnings_case.json").read_text(encoding="utf-8")
        )

    def test_follow_up_accepts_independent_channels_and_filters_late_articles(self):
        wire = "Analysts said the decline followed weaker guidance and uncertainty about the impact on operating margins."
        financial = "An analyst at a different firm said weaker demand might be more important than pressure from rising costs."
        self.observed = []

        def reply(request):
            if request.url.host == "api.deepseek.com":
                self.assertEqual(request.headers["Authorization"], "Bearer test")
                query = json.loads(request.content)["query"]
                self.assertLessEqual(len(query), 128)
                if "site:reuters.com" in query:
                    urls = ["https://www.reuters.com/dated-story?tracking=ad", "https://apnews.com/no-timestamp"]
                elif "site:cnbc.com" in query:
                    urls = ["https://www.cnbc.com/updated-late", "https://www.cnbc.com/reprint",
                            "https://www.investopedia.com/another-story"]
                else:
                    return httpx.Response(503)
                return httpx.Response(200, json={"results": [
                    {"url": url, "title": url, "date": "2026-11-20T00:00:00Z"} for url in urls
                ]})

            self.assertNotIn("Authorization", request.headers)
            if request.url.path == "/no-timestamp":
                return httpx.Response(200, text=f"<p>{wire}</p>")
            body = financial if request.url.path == "/another-story" else wire
            modified = "2026-10-21T11:00:00+00:00" if request.url.path == "/updated-late" else "2026-10-21T08:30:00+00:00"
            return httpx.Response(200, text=(
                '<meta property="article:published_time" content="2026-10-21T07:00:00+00:00">'
                f'<meta property="article:modified_time" content="{modified}"><p>{body}</p>'
            ))

        class Reasoner:
            def investigate(_, case, evidence, metrics, round_number):
                hypothesis = Hypothesis(id="H1", explanation="Concerns about margins.")
                if round_number:
                    self.observed = [item for item in evidence if item.channel]
                    return Investigation(hypotheses=[hypothesis])
                return Investigation(hypotheses=[hypothesis], searches=[
                    SearchRequest(query="guidance margins analyst", reason="Find reactions",
                                  hypothesis_id="H1", tool="market_commentary")
                ])

        with httpx.Client(transport=httpx.MockTransport(reply)) as client:
            result = build_graph(Reasoner(), LocalEvidenceStore(), max_rounds=1, countercheck=False,
                                 commentary=MarketCommentarySearch(client, "test")).invoke(
                {"case": self.case, "investigation": Investigation()}
            )
        self.assertEqual([item.channel for item in self.observed], ["wire_services", "financial_media"])
        self.assertTrue(all(item.published_at <= self.case.cutoff_at for item in self.observed))
        self.assertNotIn("?", self.observed[0].url)
        step = next(step for step in result["trace"] if step["node"] == "retrieve")
        wire_attempt, media_attempt, portal_attempt, business_attempt = step["commentary_attempts"]
        self.assertIn("unverified_publication", wire_attempt["counts"])
        self.assertIn("updated_after_window", media_attempt["counts"])
        self.assertIn("duplicate", media_attempt["counts"])
        self.assertEqual(portal_attempt["status"], "error")
        self.assertEqual(business_attempt["status"], "error")
        self.assertIn("## Market commentary coverage", render_report(result))

    def test_reaction_excerpt_reaches_specific_observations_in_later_sentences(self):
        opening = "Analysts reviewed the earnings report while traders waited for the morning bell."
        result = "The analyst cut her target, citing a decline in gross margins of 100 basis points."
        excerpt = _reaction_excerpt([opening + " " + "Quiet trading continued. " * 10 + result],
                                    {"earnings", "analyst", "gross", "margin"})
        self.assertEqual(excerpt, result)

    def test_shared_article_does_not_pick_a_different_tickers_stock_move(self):
        unrelated = "Omniview (OMNI) shares fell as analysts cut estimates over its outlook and gross margins."
        relevant = "The Brazilian tax expense surprised investors despite record sales at the streaming company."
        excerpt = _reaction_excerpt([unrelated, relevant], {"estimate", "outlook", "tax", "gross", "margin"}, "TEST")
        self.assertEqual(excerpt, relevant)

    def test_refocuses_a_previously_seen_publisher_page_without_recrawling_it(self):
        site = "https://www.investopedia.com/verified-story"
        start, end = self.case.event_at, self.case.cutoff_at
        body = ('<meta property="article:published_time" content="' + start.isoformat() + '">'
                '<p>Investors were disappointed that the next CEO was an insider from the company.</p>'
                '<p>Analysts cut their gross margin estimates as the outlook was unexpectedly weak this quarter.</p>')
        requests = []

        def respond(request):
            requests.append(request.url)
            return httpx.Response(200, text=body)

        with httpx.Client(transport=httpx.MockTransport(respond)) as client:
            source = MarketCommentarySearch(client, "test")
            def article(query):
                return source._article({"url": site}, ("investopedia.com",), "financial_media", query,
                                       start, end, False, ticker="TEST")
            initial, first = article(["ceo"])
            followup, second = article(["gross", "margin"])
            _, duplicate = article(["gross", "margin"])
        self.assertEqual((first, second, duplicate), ("accepted", "accepted", "duplicate"))
        self.assertNotEqual(initial.id, followup.id)
        self.assertEqual(initial.url, followup.url)
        self.assertEqual(len(requests), 1)
