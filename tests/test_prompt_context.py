import unittest
from pathlib import Path
from unittest.mock import Mock

from maia.models import Case, PositiveDisclosure
from maia.prompt_context import evidence_view, search_view
from maia.reasoning import APIReasoner


class PromptContextTests(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).with_name("fixtures") / "earnings_case.json"
        self.case = Case.model_validate_json(path.read_text(encoding="utf-8"))

    def test_keeps_positive_anchor_and_selects_two_verbatim_filing_passages(self):
        anchor = self.case.evidence[0]
        clause1 = "The largest customer will reduce annual delivery volume by fifty percent."
        clause2 = "Management lowered expected margin despite stable consolidated revenues."
        filing = anchor.model_copy(update={"id": "OTHER", "kind": "filing", "text": (
            "boilerplate " * 110 + clause1 + " boilerplate" * 120 + " " + clause2 + " boilerplate" * 150
        )})
        rows = evidence_view(self.case, [anchor, filing], ["largest customer volume", "expected margin"])
        self.assertEqual(rows[0]["text"], anchor.text)
        self.assertEqual(rows[1]["published_at"], filing.model_dump(mode="json")["published_at"])
        excerpts = rows[1]["excerpts"]
        self.assertEqual(len(excerpts), 2)
        self.assertEqual(sum(len(excerpt.split()) for excerpt in excerpts), 180)
        self.assertTrue(all(excerpt in filing.text for excerpt in excerpts))
        self.assertIn(clause1, excerpts[0])
        self.assertIn(clause2, excerpts[1])
        self.assertNotIn("excerpts", filing.model_dump())

    def test_disclosure_fallback_scans_remaining_documents(self):
        reasoner = APIReasoner.__new__(APIReasoner)
        reasoner.progressive_discovery = True
        docs = self.case.evidence
        found = PositiveDisclosure(claim="Improvement", evidence_id=docs[-1].id, quote=docs[-1].text[:10])
        reasoner._assess_disclosure = Mock(side_effect=[
            PositiveDisclosure(claim=None, evidence_id=None, quote=None), found,
        ])
        self.assertEqual(reasoner.assess_disclosure(self.case.ticker, docs), found)
        self.assertEqual([call.args[1] for call in reasoner._assess_disclosure.call_args_list], [docs[:3], docs[3:]])

    def test_revision_view_retains_quantitative_evidence_and_pending_assessment_ids(self):
        result = {"selected_model": "market_ols", "models": {"market_ols": {"abnormal_return": -0.1}},
                  "event_window": ["2025-01-01", "2025-01-02"], "fit_window": ["2024-01-01", "2024-06-30"]}
        actions = [{"id": "R1-Q1", "tool": "estimate_abnormal_return", "result": "pending",
                    "new_evidence_ids": ["E9"], "tool_result": result}]
        projected = search_view(actions)[0]
        self.assertEqual(projected["new_evidence_ids"], ["E9"])
        self.assertEqual(projected["tool_result"]["models"]["market_ols"]["abnormal_return"], -0.1)
        self.assertNotIn("fit_window", projected["tool_result"])
