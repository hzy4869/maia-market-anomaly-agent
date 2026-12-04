import unittest
from datetime import timedelta
from pathlib import Path

from maia.earnings import EarningsExtraction, EarningsFigure, compare_earnings
from maia.graph import build_graph
from maia.models import Case, Evidence, Investigation
from maia.providers import LocalEvidenceStore
from maia.report import render_report


class EarningsVerificationTests(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).with_name("fixtures") / "earnings_case.json"
        self.case = Case.model_validate_json(path.read_text(encoding="utf-8"))
        self.header = "($ in millions, except per share data) Q2-2025 Q3-2025"
        self.actual = Evidence(
            id="F1", title="Fiscal Q3 2025 results", kind="filing", source="Issuer",
            published_at=self.case.event_at,
            text=f"{self.header} Total revenues 21,432 22,496 -12% "
                 "EPS, diluted (non-GAAP) (1) 0.52 0.40 -23%",
        )
        self.preview = Evidence(
            id="N1", title="Fiscal Q3 2025 earnings preview", kind="news", source="Preview",
            published_at=self.case.event_at - timedelta(days=1),
            text="Analysts expect total revenue of $22.74 billion. The consensus for adjusted EPS is 42 cents.",
        )
        self.figures = [
            EarningsFigure(evidence_id="F1", side="actual", metric="revenue", period_quote="Q3-2025",
                           quote="Total revenues 21,432 22,496 -12%", label="Total revenues",
                           amount="22,496", table_header=self.header),
            EarningsFigure(evidence_id="N1", side="estimate", metric="revenue", period_quote="Fiscal Q3 2025",
                           quote="Analysts expect total revenue of $22.74 billion", label="total revenue",
                           amount="$22.74 billion"),
            EarningsFigure(evidence_id="F1", side="actual", metric="eps", period_quote="Q3-2025",
                           quote="EPS, diluted (non-GAAP) (1) 0.52 0.40 -23%", label="EPS, diluted (non-GAAP)",
                           amount="0.40", table_header=self.header),
            EarningsFigure(evidence_id="N1", side="estimate", metric="eps", period_quote="Fiscal Q3 2025",
                           quote="The consensus for adjusted EPS is 42 cents", label="adjusted EPS",
                           amount="42 cents"),
        ]

    def verify(self, *, figures=None, preview=None):
        return compare_earnings(self.case, [self.actual, preview or self.preview],
                                EarningsExtraction(figures=figures if figures is not None else self.figures))

    def test_converts_revenue_and_blocks_incompatible_eps(self):
        result = self.verify()
        revenue, eps = result["checks"]
        self.assertEqual(revenue["status"], "miss")
        self.assertEqual(revenue["shortfall_evidence"], "supports")
        self.assertEqual(revenue["difference"], "-244000000")
        self.assertEqual(revenue["actual"]["value"], "22496000000")
        self.assertEqual(eps["status"], "basis_mismatch")
        self.assertEqual(eps["estimate"]["value"], "0.42")
        self.assertNotIn("difference", eps)

    def test_beat_and_eps_cents_conversion_with_matching_basis(self):
        text = "Analysts expect total revenue of $22.279 billion. The consensus for adjusted diluted EPS is 39 cents."
        preview = self.preview.model_copy(update={"text": text})
        figures = self.figures.copy()
        figures[1] = figures[1].model_copy(update={"amount": "$22.279 billion", "quote": text.split(". ")[0]})
        figures[3] = figures[3].model_copy(update={"label": "adjusted diluted EPS", "amount": "39 cents",
                                                  "quote": text.split(". ")[1].rstrip(".")})
        revenue, eps = self.verify(figures=figures, preview=preview)["checks"]
        self.assertEqual((revenue["status"], eps["status"]), ("beat", "beat"))
        self.assertEqual(revenue["shortfall_evidence"], "weakens")
        self.assertEqual((revenue["difference"], eps["difference"]), ("217000000", "0.01"))

    def test_blocks_after_release_estimates_and_wrong_table_column(self):
        shifted = self.preview.model_copy(update={"published_at": self.case.event_at})
        figures = [self.figures[0].model_copy(update={"amount": "21,432"}), self.figures[1]]
        verified = self.verify(figures=figures, preview=shifted)
        self.assertEqual(verified["observations"], [])
        self.assertEqual(verified["checks"][0]["missing"], ["actual", "estimate"])
        self.assertEqual({item["reason"] for item in verified["rejected"]},
                         {"unverified_value_or_unit", "estimate_not_available_before_release"})
        updated_late = self.preview.model_copy(update={"updated_at": self.case.event_at})
        checked = self.verify(preview=updated_late)
        self.assertEqual(checked["checks"][0]["missing"], ["estimate"])
        self.assertEqual(checked["rejected"][0]["reason"], "estimate_not_available_before_release")

    def test_blocks_quarter_mismatch_and_prevents_substring_amount(self):
        preview = self.preview.model_copy(update={"title": "Fiscal Q2 2025 earnings preview"})
        previous_quarter = self.figures[1].model_copy(update={"period_quote": "Fiscal Q2 2025"})
        revenue = self.verify(figures=[self.figures[0], previous_quarter], preview=preview)["checks"][0]
        self.assertEqual(revenue["status"], "period_mismatch")
        wrong_amount = self.figures[1].model_copy(update={"amount": "$22.7"})
        result = self.verify(figures=[self.figures[0], wrong_amount])
        self.assertEqual(result["checks"][0]["missing"], ["estimate"])
        self.assertEqual(result["rejected"][0]["reason"], "unverified_value_or_unit")

    def test_compact_fiscal_period_and_negative_eps(self):
        basis = "GAAP diluted EPS"
        actual = self.actual.model_copy(update={"title": "Q3FY25", "text": f"{basis} was -$0.02."})
        preview = self.preview.model_copy(update={"text": f"Analysts expect {basis} of -$0.05."})
        figures = [
            EarningsFigure(evidence_id="F1", side="actual", metric="eps", period_quote="Q3FY25",
                           quote=actual.text, label=basis, amount="-$0.02"),
            EarningsFigure(evidence_id="N1", side="estimate", metric="eps", period_quote="Fiscal Q3 2025",
                           quote=preview.text, label=basis, amount="-$0.05"),
        ]
        eps = compare_earnings(self.case, [actual, preview], EarningsExtraction(figures=figures))["checks"][1]
        self.assertEqual((eps["status"], eps["actual"]["value"], eps["difference"]), ("beat", "-0.02", "0.03"))

    def test_normalized_period_uses_exact_publisher_anchor(self):
        preview = self.preview.model_copy(update={"title": "Earnings preview", "period_context": ["q3-fy2025"]})
        checks = self.verify(preview=preview)["checks"]
        self.assertEqual(checks[0]["status"], "miss")
        self.assertEqual(checks[0]["estimate"]["period_quote"], "q3-fy2025")

    def test_partial_quarter_uses_unambiguous_same_source_anchor(self):
        actual = self.actual.model_copy(update={
            "title": "Third Quarter and Fiscal Year 2025 Results",
            "text": "Third Quarter total revenue was $22.496 billion.",
        })
        preview = self.preview.model_copy(update={
            "title": "Analyst preview", "period_context": ["q3-fy2025"],
            "text": "Analysts expect total revenue of $22.74 billion for the fiscal third quarter.",
        })
        extraction = EarningsExtraction(figures=[
            self.figures[0].model_copy(update={"period_quote": "Third Quarter", "quote": actual.text,
                                                "label": "total revenue", "amount": "$22.496 billion",
                                                "table_header": None}),
            self.figures[1].model_copy(update={"period_quote": "fiscal third quarter", "quote": preview.text}),
        ])
        checks = compare_earnings(self.case, [actual, preview], extraction)["checks"]
        self.assertEqual(checks[0]["status"], "miss")
        self.assertEqual(checks[0]["actual"]["period_quote"], "Third Quarter and Fiscal Year 2025")
        self.assertEqual(checks[0]["estimate"]["period_quote"], "q3-fy2025")

        for markers in ([], ["Q3 FY2024"], ["Q3 FY2024", "Q3 FY2025"], ["Q2 FY2025"]):
            with self.subTest(markers=markers):
                changed = preview.model_copy(update={"period_context": markers})
                result = compare_earnings(self.case, [actual, changed], extraction)
                self.assertNotIn("difference", result["checks"][0])
                if markers == ["Q3 FY2024"]:
                    self.assertEqual(result["checks"][0]["status"], "period_mismatch")
                else:
                    self.assertEqual(result["rejected"][0]["reason"], "unverified_fiscal_quarter")

    def test_graph_passes_compared_figures_and_renders_step(self):
        fixtures = self.figures

        class Reasoner:
            def extract_earnings(self, case, evidence):
                return EarningsExtraction(figures=fixtures)

            def investigate(self, case, evidence, metrics, round_number, *, earnings_checks):
                self_checks.extend(earnings_checks)
                self_ids.update(item.id for item in evidence)
                return Investigation()

        self_checks, self_ids = [], set()
        self.case.evidence.extend([self.actual, self.preview])
        result = build_graph(Reasoner(), LocalEvidenceStore(), 0, countercheck=False, earnings_check=True).invoke(
            {"case": self.case, "investigation": Investigation()}
        )
        self.assertEqual(self_checks[0]["status"], "miss")
        self.assertTrue({"F1", "N1"} <= self_ids)
        report = render_report(result)
        self.assertIn("[EARNINGS CHECK]", report)
        self.assertIn("Earnings surprise verification", report)
        self.assertIn("basis mismatch", report)
