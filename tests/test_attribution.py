import unittest
from datetime import timedelta
from pathlib import Path

from maia.attribution import (AttributionAssessment, MechanismAssessment, ObservationSpan, PairJudgment, PairReview,
                              decide_attribution, find_filing_context, pairs_for_review)
from maia.models import Case, Hypothesis, Investigation


class AttributionTests(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).with_name("fixtures") / "earnings_case.json"
        self.case = Case.model_validate_json(path.read_text(encoding="utf-8"))
        self.fact = self.case.evidence[0].model_copy(update={
            "id": "FACT", "kind": "filing", "url": "https://issuer.example/results",
            "text": "The company lowered gross margin guidance to 36 percent.",
        })
        self.reaction = self.fact.model_copy(update={
            "id": "NEWS", "kind": "news", "source": "Independent analyst",
            "url": "https://research.example/reaction",
            "text": "Analysts reduced their estimates after the lower gross margin outlook.",
            "published_at": self.case.event_at + timedelta(minutes=1),
        })
        self.investigation = Investigation(hypotheses=[
            Hypothesis(id="H1", explanation="Lower margins."),
            Hypothesis(id="H2", explanation="Sector selloff.", supporting_ids=["FACT", "NEWS"]),
        ])
        self.primary = MechanismAssessment(
            hypothesis_id="H1", mechanism="Lower margins", interpretation="Margin pressure led the comparison.",
            key_gap="Dated estimates for the same quarter.",
            issuer_facts=[ObservationSpan(evidence_id="FACT", quote=self.fact.text)],
            market_reactions=[ObservationSpan(evidence_id="NEWS", quote=self.reaction.text)],
        )
        self.rival = MechanismAssessment(hypothesis_id="H2", mechanism="Sector selloff",
                                         interpretation="Sector pressure.", key_gap="Sector residual.")

    def decide(self, reaction=None, primary=None, rival=None):
        assessment = AttributionAssessment(candidates=[rival or self.rival, primary or self.primary])
        return decide_attribution(self.case, [self.fact, reaction or self.reaction], self.investigation, assessment)

    def test_independent_quoted_pair_beats_contextual_citations(self):
        conclusion, audit = self.decide()
        self.assertEqual((conclusion.status, conclusion.hypothesis_id), ("leading", "H1"))
        self.assertEqual(conclusion.evidence_ids, ["FACT", "NEWS"])
        self.assertEqual([row["strength"] for row in audit["candidates"]], [3, 1])

    def test_rejects_future_fabricated_and_same_publisher_pairs(self):
        for changed in ({"updated_at": self.case.cutoff_at + timedelta(seconds=1)},
                        {"text": "Another observation."}, {"url": self.fact.url}):
            with self.subTest(changed=changed):
                conclusion, audit = self.decide(reaction=self.reaction.model_copy(update=changed))
                self.assertEqual(conclusion.status, "inconclusive")
                self.assertLess(audit["candidates"][0]["strength"], 3)

    def test_counterevidence_and_rival_with_equivalent_proof_block_unique_lead(self):
        opposed = self.primary.model_copy(update={"conflicting_observations": self.primary.market_reactions})
        rival = self.primary.model_copy(update={"hypothesis_id": "H2"})
        self.assertEqual(self.decide(primary=opposed)[0].status, "inconclusive")
        self.assertEqual(self.decide(rival=rival)[0].status, "inconclusive")

    def test_gross_margin_and_ebitda_do_not_match_via_generic_revenue_words(self):
        issuer = self.fact.model_copy(update={"text": "Adjusted EBITDA was 67 percent of forecast revenue."})
        reaction = self.reaction.model_copy(update={"text": "Analysts pointed to gross margin pressure from AI revenue."})
        assessment = AttributionAssessment(candidates=[self.primary.model_copy(update={
            "issuer_facts": [ObservationSpan(evidence_id=issuer.id, quote=issuer.text)],
            "market_reactions": [ObservationSpan(evidence_id=reaction.id, quote=reaction.text)],
        })])
        conclusion, audit = decide_attribution(self.case, [issuer, reaction], self.investigation, assessment)
        self.assertEqual(conclusion.status, "inconclusive")
        row = audit["candidates"][0]
        self.assertEqual(row["mismatched_pairs"][0]["issuer_measures"], ["EBITDA"])
        self.assertEqual(row["mismatched_pairs"][0]["market_measures"], ["gross margin"])

    def test_a_reported_revenue_beat_does_not_refute_weak_forward_guidance(self):
        issuer = self.fact.model_copy(update={"text": "Revenue guidance for the next quarter is $8 billion."})
        reaction = self.reaction.model_copy(update={"text": "Investors focused on the lower quarterly revenue outlook."})
        reported = self.reaction.model_copy(update={"id": "BEAT", "text": "Quarterly reported revenue beat estimates."})
        assessment = AttributionAssessment(candidates=[self.primary.model_copy(update={
            "issuer_facts": [ObservationSpan(evidence_id=issuer.id, quote=issuer.text)],
            "market_reactions": [ObservationSpan(evidence_id=reaction.id, quote=reaction.text)],
            "conflicting_observations": [ObservationSpan(evidence_id=reported.id, quote=reported.text)],
        })])
        conclusion, audit = decide_attribution(self.case, [issuer, reaction, reported], self.investigation, assessment)
        self.assertEqual(conclusion.status, "leading")
        self.assertEqual(audit["candidates"][0]["conflicting_observations"], [])
        self.assertEqual(audit["candidates"][0]["other_observations"][0]["evidence_id"], "BEAT")

    def test_reported_margin_above_prior_guidance_does_not_refute_next_quarter_pressure(self):
        issuer = self.fact.model_copy(update={
            "kind": "transcript", "text": "We expect Q1 consolidated gross margin to decline sequentially.",
        })
        reaction = self.reaction.model_copy(update={
            "text": "The company expects its gross margin to contract next quarter, concerning investors.",
        })
        reported = issuer.model_copy(update={
            "id": "ACTUAL", "text": "Gross margin was 77.9% of revenue in the quarter, better than we originally guided.",
        })
        assessment = AttributionAssessment(candidates=[self.primary.model_copy(update={
            "issuer_facts": [ObservationSpan(evidence_id=issuer.id, quote=issuer.text)],
            "market_reactions": [ObservationSpan(evidence_id=reaction.id, quote=reaction.text)],
            "conflicting_observations": [ObservationSpan(evidence_id=reported.id, quote=reported.text)],
        })])
        conclusion, audit = decide_attribution(self.case, [issuer, reaction, reported], self.investigation, assessment)
        self.assertEqual(conclusion.status, "leading")
        self.assertEqual(audit["candidates"][0]["conflicting_observations"], [])
        self.assertEqual(audit["candidates"][0]["other_observations"][0]["evidence_id"], "ACTUAL")

    def test_filing_context_prefers_forward_revenue_and_excludes_later_disclosures(self):
        reported = self.fact.model_copy(update={"id": "ACTUAL", "text": "Quarterly reported revenue grew 20%."})
        forward = self.fact.model_copy(update={"id": "FORECAST", "text": "Revenue guidance for the next quarter is $8 billion."})
        future = forward.model_copy(update={"id": "FUTURE", "published_at": self.case.cutoff_at + timedelta(days=1)})
        reaction = self.reaction.model_copy(update={"text": "Investors focused on the lower quarterly revenue outlook."})
        case = self.case.model_copy(update={"evidence": [reported, future, forward]})
        self.assertEqual(find_filing_context(case, [reaction], set()), [forward])
        self.assertEqual(find_filing_context(case, [reaction], {forward.id}), [])

    def test_semantic_review_can_reject_a_pair_for_the_wrong_mechanism(self):
        rival = self.primary.model_copy(update={"hypothesis_id": "H2", "mechanism": "Sector rotation"})
        assessment = AttributionAssessment(candidates=[rival, self.primary])
        args = (self.case, [self.fact, self.reaction], self.investigation, assessment)
        unchecked, audit = decide_attribution(*args)
        self.assertEqual(unchecked.status, "inconclusive")
        pairs = pairs_for_review(audit)
        review = PairReview(judgments=[
            PairJudgment(pair_id=pair["pair_id"], supports_mechanism=pair["mechanism"] != "Sector rotation",
                         reason="The spread of investor attention is about the operating outlook.") for pair in pairs
        ])
        checked, audit = decide_attribution(*args, review)
        self.assertEqual((checked.status, checked.hypothesis_id), ("leading", "H1"))
        self.assertEqual(audit["candidates"][1]["unconfirmed_pairs"][0]["issuer_quote"], self.fact.text)
        self.assertEqual(decide_attribution(*args, PairReview(judgments=[]))[0].status, "inconclusive")

    def test_partner_ticker_and_typography_preserve_the_verified_passage(self):
        issuer = self.fact.model_copy(update={
            "text": "We agreed with our largest customer to lower its volume by 50 percent.",
        })
        reaction = self.reaction.model_copy(update={
            "text": "TEST’s plan to cut customer volume with a retailer (NASDAQ:BIG) concerned investors.",
        })
        assessment = AttributionAssessment(candidates=[self.primary.model_copy(update={
            "issuer_facts": [ObservationSpan(evidence_id=issuer.id, quote=issuer.text)],
            "market_reactions": [ObservationSpan(evidence_id=reaction.id, quote=reaction.text.replace("’", "'"))],
        })])
        conclusion, audit = decide_attribution(self.case, [issuer, reaction], self.investigation, assessment)
        self.assertEqual(conclusion.status, "leading")
        self.assertEqual(audit["candidates"][0]["market_reactions"][0]["quote"], reaction.text)
