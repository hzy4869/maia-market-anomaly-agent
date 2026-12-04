from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


MAX_INITIAL_HYPOTHESES = 5
MAX_ACTIVE_HYPOTHESES = 8
GuidanceMetric = Literal["capex", "operating_expenses", "gross_margin", "revenue_guidance"]
EarningsMetric = Literal["revenue", "eps", "capex", "operating_expenses", "gross_margin", "revenue_guidance"]
ToolName = Literal["local_search", "market_commentary", "compare_peer_returns",
                   "check_earnings_expectation", "search_earnings_call", "estimate_abnormal_return"]


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Evidence(Record):
    id: str = Field(min_length=1)
    title: str
    text: str = Field(min_length=1)
    source: str
    url: str = ""
    published_at: datetime
    updated_at: datetime | None = None
    kind: Literal["filing", "news", "market", "transcript", "other"]
    channel: str | None = None
    author: str | None = None
    period_context: list[str] = Field(default_factory=list)


class PriceWindow(Record):
    start_at: datetime
    end_at: datetime
    stock_start: float = Field(gt=0)
    stock_end: float = Field(gt=0)
    benchmark_start: float = Field(gt=0)
    benchmark_end: float = Field(gt=0)
    benchmark_ticker: str | None = None
    source: str | None = None


class Case(Record):
    case_id: str = Field(pattern=r"^[A-Za-z0-9_-]+$")
    ticker: str
    event_at: datetime
    cutoff_at: datetime
    positive_claim: str
    positive_evidence_ids: list[str] = Field(min_length=1)
    synthetic: bool = False
    prices: PriceWindow
    evidence: list[Evidence]

    @model_validator(mode="after")
    def validate_case(self):
        timestamps = [self.event_at, self.cutoff_at, self.prices.start_at,
                      self.prices.end_at] + [e.published_at for e in self.evidence]
        timestamps.extend(e.updated_at for e in self.evidence if e.updated_at is not None)
        if any(t.utcoffset() is None for t in timestamps):
            raise ValueError("All timestamps must include a timezone offset")
        if not self.prices.start_at <= self.event_at <= self.prices.end_at <= self.cutoff_at:
            raise ValueError("Require price start <= event <= price end <= cutoff")
        ids = [e.id for e in self.evidence]
        if len(ids) != len(set(ids)):
            raise ValueError("Evidence IDs must be unique")
        if not set(self.positive_evidence_ids) <= set(ids):
            raise ValueError("Positive claim references unknown evidence")
        if any(e.published_at > self.cutoff_at for e in self.evidence
               if e.id in self.positive_evidence_ids):
            raise ValueError("Positive claim cannot cite evidence after cutoff")
        return self


class Hypothesis(Record):
    id: str
    explanation: str
    supporting_ids: list[str] = Field(default_factory=list)
    opposing_ids: list[str] = Field(default_factory=list)
    missing: list[str] = Field(default_factory=list)
    support_test: str | None = Field(default=None, max_length=600)
    weaken_test: str | None = Field(default=None, max_length=600)


class TestableHypothesis(Hypothesis):
    support_test: str = Field(min_length=1, max_length=600)
    weaken_test: str = Field(min_length=1, max_length=600)

    @model_validator(mode="after")
    def check_tests(self):
        tests = {" ".join(value.casefold().split()) for value in (self.support_test, self.weaken_test)}
        if "" in tests or len(tests) != 2:
            raise ValueError("Provide distinct observations that would support and weaken the hypothesis")
        return self


class HypothesisProposal(TestableHypothesis):
    trigger_ids: list[str] = Field(min_length=1, max_length=5)


class TestContrast(Record):
    alternative_hypothesis_id: str = Field(min_length=1)
    expected_if_primary: str = Field(min_length=1, max_length=400)
    expected_if_alternative: str = Field(min_length=1, max_length=400)


class SearchRequest(Record):
    query: str = Field(min_length=1)
    reason: str
    hypothesis_id: str | None = None
    test: Literal["support", "weaken"] | None = None
    tool: ToolName = "local_search"
    time_window: Literal["reaction", "pre_event_expectations"] = "reaction"
    metric: EarningsMetric | None = None
    fiscal_period: str | None = Field(default=None, pattern=r"^(Q[1-4]|FY) 20\d{2}$")
    action_id: str | None = None
    contrast: TestContrast | None = None


class PlannedSearch(SearchRequest):
    hypothesis_id: str = Field(min_length=1)
    test: Literal["support", "weaken"]


class RecoveryChoice(Record):
    action: Literal["repair_issuer", "check_archived_estimate", "stop"]
    reason: str = Field(min_length=1, max_length=500)


class TestAssessment(Record):
    search_id: str
    result: Literal["supports", "weakens", "inconclusive"]
    reason: str = Field(min_length=1, max_length=400)
    evidence_ids: list[str] = Field(default_factory=list, max_length=5)


class Investigation(Record):
    hypotheses: list[Hypothesis] = Field(default_factory=list, max_length=MAX_ACTIVE_HYPOTHESES)
    searches: list[SearchRequest] = Field(default_factory=list, max_length=3)
    new_hypotheses: list[HypothesisProposal] = Field(default_factory=list, max_length=3)
    retired_hypothesis_ids: list[str] = Field(default_factory=list, max_length=MAX_ACTIVE_HYPOTHESES)
    test_assessments: list[TestAssessment] = Field(default_factory=list, max_length=3)


class PlannedInvestigation(Investigation):
    hypotheses: list[TestableHypothesis] = Field(default_factory=list, max_length=MAX_ACTIVE_HYPOTHESES)
    searches: list[PlannedSearch] = Field(default_factory=list, max_length=3)


class Conclusion(Record):
    status: Literal["leading", "inconclusive", "not_applicable"]
    summary: str = Field(min_length=1, max_length=1800)
    hypothesis_id: str | None = None
    evidence_ids: list[str] = Field(default_factory=list, max_length=12)
    key_gap: str | None = Field(default=None, max_length=600)

    @model_validator(mode="after")
    def check_assessment(self):
        if not self.summary.strip():
            raise ValueError("Conclusion requires a summary")
        if self.status == "leading" and self.hypothesis_id is None:
            raise ValueError("A leading conclusion requires a selected hypothesis")
        if self.hypothesis_id is not None:
            if self.status == "not_applicable":
                raise ValueError("A skipped conclusion may not select a hypothesis")
            if not self.hypothesis_id.strip() or not self.evidence_ids:
                raise ValueError("A selected hypothesis requires an ID and cited evidence")
        if self.status != "not_applicable" and not (self.key_gap and self.key_gap.strip()):
            raise ValueError("Conclusion requires the most important remaining evidence gap")
        return self


class DirectionalThesis(Record):
    side: Literal["long", "short", "flat"]
    reason: str = Field(min_length=1, max_length=800)
    invalidation: str = Field(min_length=1, max_length=500)


class DirectionDecision(DirectionalThesis):
    pair_ids: list[str] = Field(default_factory=list, max_length=8)


class FilingDirectionDecision(DirectionalThesis):
    evidence_ids: list[str] = Field(default_factory=list, max_length=8)


class PositiveDisclosure(Record):
    claim: str | None = Field(max_length=600)
    evidence_id: str | None
    quote: str | None = Field(max_length=900)

    @model_validator(mode="after")
    def check_citation(self):
        fields = (self.claim, self.evidence_id, self.quote)
        if not (all(value and value.strip() for value in fields) or all(value is None for value in fields)):
            raise ValueError("A positive claim requires both the evidence ID and exact quote")
        return self
