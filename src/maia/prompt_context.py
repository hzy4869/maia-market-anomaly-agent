"""Extractive views of the evidence ledger for the model's current task."""

import re
from collections import Counter
from itertools import combinations


_COMMON = set("about after analyst annual before company during event evidence fiscal from into market next "
              "price quarter reported reports results shares stock that their this year were what where with".split())
_WINDOW = 90


def _words(text):
    return {word for word in re.findall(r"[a-z][a-z0-9-]{2,}", text.casefold()) if word not in _COMMON}


def _excerpts(text, query_terms, frequency):
    words = text.split()
    starts = range(0, len(words) - _WINDOW + 1, 30)
    starts = sorted({*starts, len(words) - _WINDOW})

    matches = {start: _words(" ".join(words[start:start + _WINDOW])) & query_terms for start in starts}
    interior = {start: len(_words(" ".join(words[start + 12:start + _WINDOW - 12])) & query_terms)
                for start in starts}

    def coverage(pair):
        distinct = matches[pair[0]] | matches[pair[1]]
        return (sum(1 / (1 + frequency[token]) for token in sorted(distinct)),
                interior[pair[0]] + interior[pair[1]])

    selected = max((pair for pair in combinations(starts, 2) if pair[1] - pair[0] >= _WINDOW), key=coverage)
    return [" ".join(words[start:start + _WINDOW]) for start in selected]


def evidence_view(case, items, hints=()):
    """Keep source IDs, times and verbatim passages without modifying the underlying ledger."""
    source_terms = [_words(item.text) for item in items if item.kind == "filing"]
    frequency = Counter(term for terms in source_terms for term in terms)
    queries = [case.positive_claim, *hints, *(item.text for item in items if item.kind == "news")]
    query_terms = set().union(*(_words(text) for text in queries if text))
    rows = []
    for item in items:
        row = item.model_dump(mode="json", exclude={"url"}, exclude_none=True, exclude_defaults=True)
        if (item.kind == "filing" and item.id not in case.positive_evidence_ids
                and len(item.text.split()) > 2 * _WINDOW and query_terms):
            row["excerpts"] = _excerpts(row.pop("text"), query_terms, frequency)
        rows.append(row)
    return rows


def hypothesis_hints(hypotheses):
    return [text for h in hypotheses for text in (h.explanation, h.support_test, h.weaken_test, *h.missing) if text]


def search_view(searches):
    keys = {"id", "tool", "query", "hypothesis_id", "test", "condition", "contrast", "time_window", "metric",
            "fiscal_period", "evidence_ids", "new_evidence_ids", "result", "assessment", "assessment_ids"}
    rows = []
    for search in searches:
        row = {key: value for key, value in search.items() if key in keys and value is not None}
        if result := search.get("tool_result"):
            if search["tool"] == "estimate_abnormal_return":
                row["tool_result"] = {key: result[key] for key in (
                    "status", "event_window", "selected_model", "ols_direction_agreement", "reference_returns",
                    "interpretation", "reason",
                ) if key in result}
                row["tool_result"]["models"] = {name: {key: model[key] for key in (
                    "expected_return", "abnormal_return", "historical_lower_tail_count", "outside_fit_range",
                ) if key in model} for name, model in result.get("models", {}).items()}
            else:
                # Earnings comparisons are supplied separately as earnings_checks.
                row["tool_result"] = {key: value for key, value in result.items() if key not in {
                    "lookup_attempts", "checks", "observations", "rejected", "preview_sources",
                }}
        rows.append(row)
    return rows
