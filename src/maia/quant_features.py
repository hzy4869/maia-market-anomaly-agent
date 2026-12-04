"""Build dated structured and MAIA-specific features from frozen investigation inputs."""

import json
from datetime import datetime, timezone
from math import isfinite
from statistics import median
from urllib.parse import urlsplit

from pydantic import ValidationError

from .attribution import AttributionAssessment, PairReview, decide_attribution
from .commentary import MarketCommentarySearch
from .earnings import EarningsExtraction, EarningsFigure, compare_earnings, reported_period
from .graph import build_graph
from .investigation_tools import InvestigationTools
from .models import Case, Evidence, Investigation
from .providers import LocalEvidenceStore


PRICE_FEATURES = ("stock_reaction", "industry_reaction", "relative_reaction")
FINANCIAL_FEATURES = ("revenue_surprise", "eps_adjusted_surprise", "eps_gaap_surprise", "guidance_surprise")
AGENT_FEATURES = ("reaction_publishers", "corroborated_mechanisms", "call_mechanisms")
COMPARISON_STATUS = {"beat", "miss", "in_line", "within_reported_precision", "guidance_above_estimate",
                     "guidance_below_estimate", "estimate_inside_guidance"}


def case_key(case):
    return case.case_id, case.ticker, case.event_at


def archive_index(directory, event_cases):
    keys = {case_key(case) for case in event_cases}
    index = {}
    for path in directory.rglob("state.json"):
        try:
            state = json.loads(path.read_text(encoding="utf-8-sig"))
            if not state.get("case") or state.get("config", {}).get("input") == "replay":
                continue
            case = Case.model_validate(state["case"])
        except (OSError, ValueError):
            continue
        if not case.synthetic and case_key(case) in keys:
            index.setdefault(case_key(case), []).append((path, state, case))
    return {key: sorted(rows, key=lambda row: (row[0].parent.name, str(row[0])), reverse=True)
            for key, rows in index.items()}


def _availability(item):
    if (item.published_at.utcoffset() is None or
            item.updated_at is not None and item.updated_at.utcoffset() is None):
        return None
    return max(item.published_at, item.updated_at or item.published_at)


def visible_evidence(rows, cutoff):
    sources = {}
    for row in rows:
        item = Evidence.model_validate(row)
        at = _availability(item)
        if at is not None and at <= cutoff:
            if item.id in sources and sources[item.id] != item:
                raise ValueError(f"Conflicting evidence {item.id}")
            sources[item.id] = item
    return sources


def _extract_verified(case, state, source, candidates, evidence_book):
    sources = visible_evidence([*state["case"]["evidence"], *state.get("evidence", [])], case.cutoff_at)
    blocks = [state.get("earnings", {}), *(r.get("tool_result", {}) for r in state.get("search_results", []))]
    observed_period = reported_period(case)
    for block in blocks:
        figures = []
        for observation in block.get("observations", []):
            try:
                figures.append(EarningsFigure.model_validate({key: observation[key]
                               for key in EarningsFigure.model_fields if key in observation}))
            except ValidationError:
                continue
        if not figures:
            continue
        checked = compare_earnings(case, list(sources.values()), EarningsExtraction(figures=figures[:20]),
                                   metrics=("revenue", "eps", "revenue_guidance"))
        for item in checked["observations"]:
            if item["metric"] in {"revenue", "eps"} and item["period"] != observed_period:
                continue
            if item["metric"] == "revenue_guidance" and item["period"] == observed_period:
                continue
            key = (item["side"], item["metric"], item["period"], item["basis"], item["url"], item["quote"])
            evidence_book.setdefault(key, {**item, "archive": source})
        for row in checked["checks"]:
            if row["status"] not in COMPARISON_STATUS:
                continue
            actual, estimate = row["actual"], row["estimate"]
            metric, period = row["metric"], actual["period"]
            if (metric in {"revenue", "eps"} and period != observed_period
                    or metric == "revenue_guidance" and period == observed_period):
                continue
            if metric == "eps" and actual["basis"] not in {"GAAP", "adjusted"}:
                continue
            key = (f"eps_{actual['basis'].lower()}_surprise" if metric == "eps" else
                   "guidance_surprise" if metric == "revenue_guidance" else "revenue_surprise")
            numerator = (float(actual["low"]) + float(actual["high"])) / 2 if metric == "revenue_guidance" else float(actual["value"])
            comparator = float(estimate["low"] if metric == "revenue_guidance" else estimate["value"])
            if comparator and isfinite(numerator) and isfinite(comparator):
                candidates.setdefault(key, []).append({"surprise": (numerator - comparator) / abs(comparator),
                                                        "status": row["status"], "actual": actual,
                                                        "estimate": estimate, "archive": source})


def _numeric_features(candidates):
    features, used = {}, {}
    for name in FINANCIAL_FEATURES:
        rows = candidates.get(name, [])
        consensus = [r for r in rows if r["estimate"].get("estimate_type") == "reported_consensus"]
        rows = consensus or rows
        # A feature has a single period and a single issuer value/range across saved runs.
        keys = {(r["actual"]["period"], r["actual"].get("value"), r["actual"].get("low"), r["actual"].get("high"))
                for r in rows}
        if len(keys) != 1:
            features[name] = None
            continue
        distinct = {}
        for row in rows:
            estimate = row["estimate"]
            distinct.setdefault((estimate["url"], estimate["quote"], estimate["published_at"]), row)
        used[name] = list(distinct.values())
        features[name] = median(row["surprise"] for row in used[name])
    return features, used


def _agent_features(case, state, source, archived_case):
    audit = state.get("attribution")
    if (not audit or not audit.get("proposed_assessment") or archived_case.cutoff_at > case.cutoff_at
            or archived_case.prices.start_at != case.prices.start_at or archived_case.prices.end_at != case.prices.end_at):
        return None
    original = state["evidence"]
    sources = visible_evidence(original, case.cutoff_at)
    if len(sources) != len(original):
        return None
    review = PairReview.model_validate(audit["semantic_review"]) if "semantic_review" in audit else None
    _, validated = decide_attribution(case, list(sources.values()), Investigation.model_validate(state["investigation"]),
                                      AttributionAssessment.model_validate(audit["proposed_assessment"]), review)
    rows = validated["candidates"]
    publishers = {urlsplit(sources[span["evidence_id"]].url).hostname or sources[span["evidence_id"]].source
                  for row in rows for span in row["market_reactions"]}
    pairs = [row for row in rows if review is not None and row["matched_pairs"] and not row["conflicting_observations"]]
    resolved = review is not None or not any(row["matched_pairs"] for row in rows)
    calls = sum(any(sources[pair["issuer_id"]].kind == "transcript" for pair in row["matched_pairs"]) for row in pairs)
    provenance = {"archive": source, "candidate_ids": [row["hypothesis_id"] for row in pairs],
                  "reaction_passages": [span for row in rows for span in row["market_reactions"]],
                  "reviewed_pairs": [pair for row in pairs for pair in row["matched_pairs"]]}
    used = {span["evidence_id"] for span in provenance["reaction_passages"]}
    used.update(pair["issuer_id"] for pair in provenance["reviewed_pairs"])
    provenance["sources"] = [sources[id_].model_dump(mode="json") for id_ in sorted(used)]
    return {"reaction_publishers": len(publishers), "corroborated_mechanisms": len(pairs) if resolved else None,
            "call_mechanisms": calls if resolved else None}, provenance


def _archive_timing(state, evidence_cutoff, signal_at):
    try:
        recorded = datetime.fromisoformat(state["recorded_at"])
    except (KeyError, TypeError, ValueError):
        return "archive_recorded_at_unverified"
    if recorded.utcoffset() is None:
        return "archive_recorded_at_unverified"
    if recorded < evidence_cutoff:
        return "archive_recorded_before_evidence_cutoff"
    if recorded > signal_at:
        return "archive_recorded_after_signal"
    return None


def build_features(case, archives, *, signal_at, allow_retrospective=False):
    stock = case.prices.stock_end / case.prices.stock_start - 1
    industry = case.prices.benchmark_end / case.prices.benchmark_start - 1
    candidates, observations, agent, issues = {}, {}, None, []
    for path, state, archived_case in archives:
        if case_key(case) != case_key(archived_case):
            raise ValueError("Archived signal does not match the event identity")
        # Models used to extract these figures may only have seen the allowed prefix.
        if archived_case.cutoff_at > case.cutoff_at:
            issues.append({"archive": str(path), "reason": "archive_cutoff_after_signal_evidence_window"})
            continue
        timing = _archive_timing(state, archived_case.cutoff_at, signal_at)
        if timing:
            eligible_for_diagnostics = timing != "archive_recorded_before_evidence_cutoff" and allow_retrospective
            issues.append({"archive": str(path), "reason": timing, "retrospective_only": eligible_for_diagnostics})
            if not eligible_for_diagnostics:
                continue
        try:
            _extract_verified(case, state, str(path), candidates, observations)
            if agent is None:
                agent = _agent_features(case, state, str(path), archived_case)
        except (KeyError, ValueError) as exc:
            issues.append({"archive": str(path), "reason": type(exc).__name__})
    financial, used = _numeric_features(candidates)
    semantic, provenance = agent or (dict.fromkeys(AGENT_FEATURES), None)
    return {"values": {"stock_reaction": stock, "industry_reaction": industry, "relative_reaction": stock - industry,
                       **financial, **semantic},
            "financial": used, "eligible_numeric_observations": list(observations.values()),
            "agent": provenance, "archive_issues": issues}


def investigate_case(case, client, reasoner, search_key, fmp_key=""):
    """Run the same MAIA components with a fixed single follow-up round."""
    commentary = MarketCommentarySearch(client, search_key)
    tools = InvestigationTools(client, reasoner, search_key, fmp_key)
    reasoner.allow_search = True
    reasoner.allow_market_commentary = True
    reasoner.allow_earnings_call = "search_earnings_call" in tools.catalog(case)
    graph = build_graph(reasoner, LocalEvidenceStore(), max_rounds=1, commentary=commentary,
                        earnings_check=True, earnings_previews=commentary, tools=tools, tested_attribution=True)
    result = graph.invoke({"case": case, "investigation": Investigation()}, config={"recursion_limit": 40})
    return {"recorded_at": datetime.now(timezone.utc).isoformat(),
            "case": case.model_dump(mode="json"), "evidence": [e.model_dump(mode="json") for e in result["evidence"]],
            "investigation": result["investigation"].model_dump(mode="json"), "earnings": result.get("earnings", {}),
            "search_results": result["search_results"], "attribution": result.get("attribution"),
            "config": {"input": "quant_enrichment", "model": reasoner.model}}
