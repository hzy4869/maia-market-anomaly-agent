"""Build a comparative conclusion from checked observation spans and source roles."""

import re
from urllib.parse import urlsplit

from pydantic import Field

from .models import Conclusion, Record


_SPECIFIC_MEASURES = {
    "gross margin": r"\bgross margins?\b",
    "operating margin": r"\boperating margins?\b",
    "EBITDA": r"\bEBITDA\b",
    "free cash flow": r"\bfree cash flows?\b",
    "operating cash flow": r"\b(?:operating cash flows?|cash flows? from operations)\b",
    "capital expenditure": r"\b(?:capital (?:expenditures?|spending|investments?)|capex)\b",
    "EPS": r"\b(?:EPS|earnings per (?:diluted )?share)\b",
    "annual recurring revenue": r"\b(?:ARR|annual(?:ized)? recurring revenue)\b",
    "operating income": r"\boperating (?:income|profit)\b",
    "tax expense": r"\b(?:tax (?:expenses?|charges?|disputes?|assessments?|authorities)|tax-related charge)\b",
    "healthcare costs": r"\b(?:medical (?:care |utilization |service )?(?:costs?|ratio)|(?:heightened|elevated) care activity)\b",
    "executive succession": r"\b(?:(?:external|internal|incoming|next|new) (?:CEO|chief executive)|"
                            r"(?:named|appointed|appoints?|succeeds?) (?:[^,.]{1,65}) (?:CEO|chief executive))\b",
    "customer volume": r"\b(?:customer (?:shipment |delivery )?(?:volume|deliveries)|"
                       r"(?:largest|top) customer\b[^,.]{0,70}\bvolume)\b",
}
_FORWARD = re.compile(r"\b(?:guidance|guided|outlook|forecast\w*|target(?:s|ed)?|(?:next|upcoming) quarter|"
                      r"we expect|expects|(?:is|are) expected)\b", re.I)
_REALISED_VALUE = re.compile(r"\b(?:margin|revenue|sales|profit|EPS|earnings|income)(?: rate)? "
                             r"(?:was|were|stood at)\s+\$?\d", re.I)
_REPORTED = re.compile(r"\b(?:report\w*|record|grew|posted|beat|delivered|came in)\b", re.I)
_REACTION_TONE = re.compile(
    r"\b(?:analysts? cut|concern\w*|disappoint\w*|weak\w*|underwhelm\w*|worr\w*|pressure\w*|"
    r"reduced|lower|miss\w*|downgrad\w*|below expectations|lack of|soaring|slowdown|slowing|priced in|"
    r"squeez\w*|contract\w*|cash burn|above expectations|spook\w*|skepti\w*|"
    r"short of (?:estimates|expectations)|surpris\w*|panned)\b", re.I,
)
_DIRECT_REVENUE = re.compile(r"\b(?:net sales|total revenues?|(?:sales|revenues?) (?:growth|guidance|outlook|grew|rose|fell)|"
                             r"(?:expects?|forecasts|forecasted|we forecast|guides) "
                             r"(?:annual |yearly |consolidated )?(?:sales|revenues?))\b", re.I)
_TICKER_TAG = re.compile(r"\((?:NYSE|NASDAQ|AMEX|NYSEARCA)\s*:\s*([A-Z][A-Z.]{0,8})\)|"
                         r"\(([A-Z][A-Z.]{1,8})\)\s+(?:shares|stock|fell|rose|slid|traded)\b")
_CONTEXT_TERMS = {"according", "after", "company", "earnings", "from", "quarter", "reported", "results",
                  "share", "stock", "that", "their", "this", "through", "were", "while", "with", "year"}


def financial_topics(quote):
    specific = {label for label, pattern in _SPECIFIC_MEASURES.items() if re.search(pattern, quote, re.I)}
    if _DIRECT_REVENUE.search(quote):
        specific.add("revenue")
    if not specific and re.search(r"\bcash flows?\b", quote, re.I):
        return {"cash flow"}
    return specific or ({"revenue"} if re.search(r"\b(?:revenues?|sales)\b", quote, re.I) else set())


def has_reaction_language(quote):
    return bool(_REACTION_TONE.search(quote))


def explicitly_other_ticker(quote, ticker):
    tagged = {label or bare for label, bare in _TICKER_TAG.findall(quote)}
    return bool(tagged and not re.search(rf"(?<!\w){re.escape(ticker.upper())}(?!\w)", quote))


def _horizon(quote):
    if _REALISED_VALUE.search(quote):
        return "reported"
    if _FORWARD.search(quote):
        return "forward"
    return "reported" if _REPORTED.search(quote) else None


def _terms(quote):
    return set(re.findall(r"\b[A-Za-z]{4,}\b", quote.casefold())) - _CONTEXT_TERMS


def _compatible(first, second):
    a, b = financial_topics(first), financial_topics(second)
    shared = a & b
    if shared & {"tax expense", "executive succession"}:
        return True
    horizons = {_horizon(first), _horizon(second)}
    if horizons == {"forward", "reported"}:
        return False
    if a or b:
        return bool(shared)
    return len(_terms(first) & _terms(second)) >= 2


def find_filing_context(case, reactions, observed_ids, limit=2):
    """Look up issuer context for the measures raised in this round of market coverage."""
    signals = [(measure, _horizon(item.text), _terms(item.text))
               for item in reactions if item.kind == "news" for measure in financial_topics(item.text)]
    if not signals:
        return []
    ranked = []
    for item in case.evidence:
        if (item.id in observed_ids or item.kind != "filing" or item.published_at != case.event_at
                or (item.updated_at is not None and item.updated_at > case.cutoff_at)):
            continue
        words = item.text.split()
        best = (0, 0, 0)
        for index in range(0, len(words), 20):
            passage = " ".join(words[index:index + 45])
            measures, horizon, terms = financial_topics(passage), _horizon(passage), _terms(passage)
            for measure, reaction_horizon, reaction_terms in signals:
                if measure in measures and {horizon, reaction_horizon} != {"forward", "reported"}:
                    best = max(best, (1, int(horizon is not None and horizon == reaction_horizon),
                                      len(terms & reaction_terms)))
        if best[0]:
            ranked.append((best, item))
    ranked.sort(key=lambda row: row[0], reverse=True)
    return [item for _, item in ranked[:limit]]


class ObservationSpan(Record):
    evidence_id: str = Field(min_length=1)
    quote: str = Field(min_length=1, max_length=500)


class MechanismAssessment(Record):
    hypothesis_id: str
    mechanism: str = Field(min_length=1, max_length=240)
    issuer_facts: list[ObservationSpan] = Field(default_factory=list, max_length=2)
    market_reactions: list[ObservationSpan] = Field(default_factory=list, max_length=3)
    conflicting_observations: list[ObservationSpan] = Field(default_factory=list, max_length=2)
    interpretation: str = Field(min_length=1, max_length=850)
    key_gap: str = Field(min_length=1, max_length=500)


class AttributionAssessment(Record):
    candidates: list[MechanismAssessment] = Field(max_length=8)


class PairJudgment(Record):
    pair_id: str
    supports_mechanism: bool
    reason: str = Field(min_length=1, max_length=400)


class PairReview(Record):
    judgments: list[PairJudgment] = Field(max_length=12)


def pairs_for_review(audit):
    pairs = []
    for row in audit["candidates"]:
        for pair in row["matched_pairs"][:2]:
            if len(pairs) == 12:
                return pairs
            pairs.append({**pair, "mechanism": row["mechanism"]})
    return pairs


def _text(text):
    return " ".join(text.split())


_TYPOGRAPHY = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-", "‑": "-"})


def _verbatim_span(quote, item):
    if item is None or not (query := _text(quote)):
        return ""
    text = _text(item.text)
    start = text.translate(_TYPOGRAPHY).find(query.translate(_TYPOGRAPHY))
    return text[start:start + len(query)] if start >= 0 else ""


def _origin(item):
    try:
        parsed = urlsplit(item.url)
        host = (parsed.hostname or "").removeprefix("www.") if parsed.scheme in {"https", "http"} else ""
    except ValueError:
        host = ""
    return item.source.casefold().strip(), host


def _span_rejection(case, item, quote, role):
    if item is None:
        return "evidence_unknown_or_outside_cutoff"
    if not quote:
        return "quote_not_found_in_excerpt"
    if role == "issuer_fact" and (item.kind not in {"filing", "transcript"} or item.published_at < case.event_at):
        return "issuer_source_or_time_mismatch"
    if role == "issuer_fact" and item.kind == "transcript" and "analyst" in (item.author or "").casefold():
        return "analyst_question_is_not_management_evidence"
    if role == "market_reaction":
        if item.kind != "news" or not _origin(item)[1] or item.published_at < case.event_at:
            return "reaction_source_or_time_mismatch"
        if explicitly_other_ticker(quote, case.ticker):
            return "reaction_names_other_ticker"
        if len(quote.split()) < 6 or not has_reaction_language(quote):
            return "reaction_language_not_found"
    return None


def decide_attribution(case, evidence, investigation, assessment, pair_review=None):
    hypotheses = {h.id: h for h in investigation.hypotheses}
    sources = {e.id: e for e in evidence if e.published_at <= case.cutoff_at
               and (e.updated_at is None or e.updated_at <= case.cutoff_at)}
    rows, rejected = [], []
    used_hypotheses = set()
    judgments = {item.pair_id: item for item in pair_review.judgments} if pair_review is not None else None

    def validate_spans(candidate, spans, role):
        accepted = []
        for span in spans:
            item = sources.get(span.evidence_id)
            quote = _verbatim_span(span.quote, item)
            if reason := _span_rejection(case, item, quote, role):
                rejected.append({"hypothesis_id": candidate.hypothesis_id, "evidence_id": span.evidence_id,
                                 "role": role, "reason": reason})
            else:
                accepted.append({"evidence_id": item.id, "quote": quote})
        return accepted

    for candidate_index, candidate in enumerate(assessment.candidates, 1):
        hypothesis = hypotheses.get(candidate.hypothesis_id)
        if hypothesis is None or hypothesis.id in used_hypotheses:
            rejected.append({"hypothesis_id": candidate.hypothesis_id, "reason": "Unknown or repeated candidate."})
            continue
        used_hypotheses.add(hypothesis.id)
        facts = validate_spans(candidate, candidate.issuer_facts, "issuer_fact")
        reactions = validate_spans(candidate, candidate.market_reactions, "market_reaction")
        proposed_conflicts = validate_spans(candidate, candidate.conflicting_observations, "conflicting_observation")
        matched_pairs, mismatched_pairs, unconfirmed_pairs = [], [], []
        for fact_index, fact in enumerate(facts, 1):
            issuer = sources[fact["evidence_id"]]
            fact_measures = financial_topics(fact["quote"])
            for reaction_index, reaction in enumerate(reactions, 1):
                market = sources[reaction["evidence_id"]]
                if not all(a and b and a != b for a, b in zip(_origin(issuer), _origin(market))):
                    continue
                reaction_measures = financial_topics(reaction["quote"])
                pair = {"pair_id": f"P{candidate_index}-{fact_index}-{reaction_index}",
                        "issuer_id": issuer.id, "market_id": market.id, "issuer_measures": sorted(fact_measures),
                        "market_measures": sorted(reaction_measures), "issuer_quote": fact["quote"],
                        "market_quote": reaction["quote"]}
                if _compatible(fact["quote"], reaction["quote"]):
                    judgment = judgments.get(pair["pair_id"]) if judgments is not None else None
                    if judgments is None or judgment and judgment.supports_mechanism:
                        matched_pairs.append(pair)
                    else:
                        unconfirmed_pairs.append({**pair, "reason": judgment.reason if judgment else
                                                  "No semantic judgment for this pair."})
                else:
                    mismatched_pairs.append({**pair, "issuer_horizon": _horizon(fact["quote"]),
                                               "market_horizon": _horizon(reaction["quote"])})
        focal_signals = [span["quote"] for span in reactions or facts]
        conflicts, other_observations = [], []
        for span in proposed_conflicts:
            measures, horizon = financial_topics(span["quote"]), _horizon(span["quote"])
            different_scope = focal_signals and all(
                (measures and financial_topics(signal) and not measures & financial_topics(signal))
                or {horizon, _horizon(signal)} == {"forward", "reported"} for signal in focal_signals
            )
            (other_observations if different_scope else conflicts).append(span)
        # Contextual citations such as market returns do not establish that a specific mechanism was discussed.
        contextual = sorted((set(hypothesis.supporting_ids) - set(hypothesis.opposing_ids)) & sources.keys())
        has_reaction_support = reactions and not (unconfirmed_pairs and not matched_pairs)
        strength = 3 if matched_pairs and not conflicts else 2 if has_reaction_support else 1 if facts or contextual else 0
        market_origins = []
        for pair in matched_pairs:
            origin = _origin(sources[pair["market_id"]])
            if all(all(a != b for a, b in zip(origin, previous)) for previous in market_origins):
                market_origins.append(origin)
        rows.append({
            "hypothesis_id": hypothesis.id, "mechanism": candidate.mechanism, "strength": strength,
            "issuer_facts": facts, "market_reactions": reactions, "conflicting_observations": conflicts,
            "other_observations": other_observations,
            "matched_pairs": matched_pairs, "mismatched_pairs": mismatched_pairs,
            "unconfirmed_pairs": unconfirmed_pairs,
            "matched_publishers": len(market_origins),
            "contextual": contextual, "interpretation": candidate.interpretation, "key_gap": candidate.key_gap,
        })

    def rank(row):
        return row["strength"], row["matched_publishers"] if row["strength"] == 3 else 0

    rows.sort(key=rank, reverse=True)
    if not rows or rows[0]["strength"] == 0:
        conclusion = Conclusion(status="inconclusive", summary="The available observations do not identify a leading explanation.",
                                key_gap="A dated, specific observation that distinguishes the candidate mechanisms.")
    else:
        best = rows[0]
        citations = list(dict.fromkeys(span["evidence_id"] for key in (
            "issuer_facts", "market_reactions", "conflicting_observations"
        ) for span in best[key])) or best["contextual"][:5]
        has_unique_lead = best["strength"] == 3 and (len(rows) == 1 or rank(best) > rank(rows[1]))
        interpretation = best["interpretation"]
        key_gap = best["key_gap"]
        if best["matched_pairs"] and has_unique_lead:
            pair = best["matched_pairs"][0]
            common = ", ".join(sorted(set(pair["issuer_measures"]) & set(pair["market_measures"])))
            topic = f" on {common}" if common else ""
            reaction = next(span for span in best["market_reactions"] if span["evidence_id"] == pair["market_id"])
            interpretation = (f"The company disclosure and independent market coverage support the leading "
                              f"explanation{topic}. {sources[pair['market_id']].source} reported “{reaction['quote']}”")
        elif best["mismatched_pairs"] and not best["matched_pairs"]:
            interpretation = ("Market coverage identifies a possible driver. The issuer and market passages "
                              "refer to different measurement scopes, leaving that explanation provisional.")
            key_gap = "Find a dated issuer observation for the same measure and period cited in the market reaction."
        elif any(item["hypothesis_id"] == best["hypothesis_id"] for item in rejected):
            interpretation = ("This candidate ranked highest on the checked evidence. "
                              "The attribution checks below show the verified passages.")
        conclusion = Conclusion(status="leading" if has_unique_lead else "inconclusive",
                                summary=interpretation, hypothesis_id=best["hypothesis_id"],
                                evidence_ids=citations, key_gap=key_gap)
    return conclusion, {"candidates": rows, "rejected": rejected,
                        "proposed_assessment": assessment.model_dump(mode="json"),
                        **({"semantic_review": pair_review.model_dump(mode="json")} if pair_review is not None else {})}
