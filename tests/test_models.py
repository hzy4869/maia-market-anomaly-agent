import unittest
from pathlib import Path

from maia.models import Case
from maia.providers import LocalEvidenceStore


class OfflineComponentTests(unittest.TestCase):
    def setUp(self):
        fixture = Path(__file__).with_name("fixtures") / "earnings_case.json"
        self.case = Case.model_validate_json(fixture.read_text(encoding="utf-8"))

    def test_future_positive_claim_is_rejected(self):
        raw = self.case.model_dump(mode="json")
        raw["positive_evidence_ids"] = ["E5"]
        with self.assertRaises(ValueError):
            Case.model_validate(raw)

    def test_duplicate_ids_and_naive_times_are_rejected(self):
        raw = self.case.model_dump(mode="json")
        raw["evidence"].append(raw["evidence"][0])
        with self.assertRaises(ValueError):
            Case.model_validate(raw)
        raw = self.case.model_dump(mode="json")
        raw["event_at"] = "2026-10-20T16:30:00"
        with self.assertRaises(ValueError):
            Case.model_validate(raw)

    def test_local_retrieval_starts_with_the_positive_disclosure(self):
        provider = LocalEvidenceStore()
        self.assertEqual([e.id for e in provider.initial(self.case)], ["E1"])
        self.assertIn("E2", {e.id for e in provider.search(self.case, "margin guidance")})


if __name__ == "__main__":
    unittest.main()
