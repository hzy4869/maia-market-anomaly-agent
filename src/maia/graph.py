import re
import unicodedata
from time import perf_counter
from typing import TypedDict

from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph

from .attribution import PairReview, decide_attribution, financial_topics, find_filing_context, pairs_for_review
from .commentary import MarketCommentarySearch
from .earnings import GUIDANCE_METRICS, reported_period
from .investigation_tools import FIXED_SEQUENCE, SPECIALIZED_TOOLS, run_earnings_check
from .models import (MAX_ACTIVE_HYPOTHESES, MAX_INITIAL_HYPOTHESES, Case, Conclusion,
                     Evidence, Hypothesis, Investigation, SearchRequest)
from .providers import EvidenceProvider
from .public_calls import missing_call_observation
from .reasoning import ModelResponseError, Reasoner
from .replay import visible_tool_result
from .routing import choose_action, choose_calibrated_action


class State(TypedDict, total=False):
    case: Case
    evidence: list[Evidence]
    metrics: dict
    investigation: Investigation
    round: int
    retrieved_new: bool
    new_evidence_ids: list[str]
    hypothesis_origins: dict[str, dict]
    searched_queries: list[str]
    search_results: list[dict]
    warnings: list[str]
    trace: list[dict]
    audit: dict
    conclusion: Conclusion
    attribution: dict
    earnings: dict


def _normalized(text: str) -> str:
    return " ".join(re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold()))


def _search_key(request) -> str:
    if request.action_id:
        return f"replay:{request.action_id}"
    if request.tool in {"compare_peer_returns", "estimate_abnormal_return"}:
        return request.tool
    if request.tool == "check_earnings_expectation":
        return f"{request.tool}:{request.metric}:{request.fiscal_period}"
    if request.tool == "search_earnings_call":
        return f"{request.tool}:{request.fiscal_period}:{_normalized(request.query)}"
    return f"{request.tool}:{request.time_window}:{_normalized(request.query)}"


def _assess_searches(search_results, assessments, issues):
    pending = {item["id"]: item for item in search_results if item["result"] == "pending"}
    no_new = {item["id"] for item in search_results if item["result"] == "no_new_evidence"}
    checked = {}
    for assessment in assessments:
        search_id = assessment.search_id
        search = pending.get(search_id)
        ids = list(dict.fromkeys(assessment.evidence_ids))
        reason = assessment.reason.strip()
        if search_id in no_new and assessment.result == "inconclusive" and not ids:
            continue
        if search is None or search_id in checked:
            issues.append(f"{search_id}: assessment does not match a pending search or is a duplicate")
        elif not reason or not set(ids) <= set(search["evidence_ids"]) or (
            assessment.result != "inconclusive" and not set(ids) & set(
                search["evidence_ids"] if search.get("tool_result", {}).get("status") == "compared"
                else search["new_evidence_ids"]
            )
        ):
            issues.append(f"{search_id}: assessment lacks a reason or valid search evidence")
        else:
            checked[search_id] = {"result": assessment.result, "assessment": reason, "assessment_ids": ids}
    updates = {}
    for search_id, search in pending.items():
        updates[search_id] = {**search, **checked.get(search_id, {
            "result": "unassessed", "assessment": "No valid assessment was returned for this search.",
            "assessment_ids": [],
        })}
    return [updates.get(item["id"], item) for item in search_results], list(updates.values())


def _apply_investigation(s, result, node, *, allowed_tools, max_actions, replay, require_contrast):
    round_number = s["round"]
    origins = dict(s["hypothesis_origins"])
    previous = {h.id: h for h in s["investigation"].hypotheses}
    retired = set(result.retired_hypothesis_ids) & previous.keys()
    active = {id_: h for id_, h in previous.items() if id_ not in retired} if round_number > 0 else {}
    added = []
    issues = []
    search_results = s["search_results"]
    assessed = []
    if node == "investigate" and round_number > 0:
        search_results, assessed = _assess_searches(search_results, result.test_assessments, issues)
    descriptions = {_normalized(origin["explanation"]) for origin in origins.values()}
    descriptions.update(_normalized(h.explanation) for h in previous.values())
    recent = set(s["new_evidence_ids"])
    seen_ids = set()

    for candidate in result.hypotheses:
        if candidate.id in retired:
            continue
        if candidate.id in seen_ids:
            issues.append(f"Duplicate hypothesis ID: {candidate.id}")
            continue
        seen_ids.add(candidate.id)
        description = _normalized(candidate.explanation)
        if not candidate.id.strip() or not description:
            issues.append("Skipped hypothesis without an ID or explanation")
            continue
        if candidate.id not in origins:
            if round_number > 0:
                issues.append(f"{candidate.id}: new hypothesis must be submitted with a trigger and tests")
                continue
            if description in descriptions:
                issues.append(f"{candidate.id}: duplicate hypothesis explanation")
                continue
        elif round_number > 0 and candidate.id not in previous:
            issues.append(f"{candidate.id}: cannot revise a retired hypothesis")
            continue
        if round_number == 0 and len(active) >= MAX_INITIAL_HYPOTHESES:
            issues.append(f"{candidate.id}: initial hypothesis limit reached")
            continue
        if candidate.id not in origins:
            origins[candidate.id] = {"round": 0, "node": node, "explanation": candidate.explanation,
                                     "support_test": candidate.support_test, "weaken_test": candidate.weaken_test}
        origin = origins[candidate.id]
        candidate = candidate.model_copy(update={
            "support_test": origin.get("support_test") or candidate.support_test,
            "weaken_test": origin.get("weaken_test") or candidate.weaken_test,
        })
        descriptions.add(description)
        active[candidate.id] = candidate

    for proposal in result.new_hypotheses:
        triggers = set(proposal.trigger_ids)
        description = _normalized(proposal.explanation)
        tests = {_normalized(proposal.support_test), _normalized(proposal.weaken_test)}
        if proposal.id in origins or description in descriptions:
            issues.append(f"{proposal.id}: duplicate new hypothesis")
        elif not triggers <= recent:
            issues.append(f"{proposal.id}: trigger is not evidence newly retrieved in this round")
        elif not proposal.id.strip() or not description or "" in tests or len(tests) != 2:
            issues.append(f"{proposal.id}: an ID, explanation and distinct support and weakening tests are required")
        elif len(active) >= MAX_ACTIVE_HYPOTHESES:
            issues.append(f"{proposal.id}: active hypothesis limit reached")
        else:
            origin = {"round": round_number, "node": node, "explanation": proposal.explanation,
                      "trigger_ids": sorted(triggers), "support_test": proposal.support_test,
                      "weaken_test": proposal.weaken_test}
            origins[proposal.id] = origin
            added.append(proposal.id)
            descriptions.add(description)
            active[proposal.id] = Hypothesis.model_validate(
                proposal.model_dump(include=set(Hypothesis.model_fields))
            )

    searches = []
    seen_queries = set(s["searched_queries"])
    for request in result.searches:
        if replay is not None:
            action = replay.action(request.action_id)
            if action is None:
                issues.append("Skipped search without an available replay action ID.")
                continue
            request = action.request.model_copy(update={key: getattr(request, key) for key in
                ("hypothesis_id", "test", "reason", "action_id", "contrast")})
        elif request.action_id is not None:
            issues.append("Skipped replay action in a live investigation.")
            continue
        contrast = request.contrast
        key = _search_key(request)
        if (request.hypothesis_id is not None or round_number > 0) and request.hypothesis_id not in active:
            issues.append(f"Skipped search without an active hypothesis: {request.query}")
        elif request.test and (request.hypothesis_id is None or
                               not getattr(active[request.hypothesis_id], f"{request.test}_test")):
            issues.append(f"Skipped search without a matching test: {request.query}")
        elif require_contrast and (
            contrast is None or request.hypothesis_id not in active
            or contrast.alternative_hypothesis_id not in active
            or contrast.alternative_hypothesis_id == request.hypothesis_id
            or len({_normalized(contrast.expected_if_primary), _normalized(contrast.expected_if_alternative)} - {""}) != 2
        ):
            issues.append(f"Skipped search without distinct predicted outcomes for two active hypotheses: {request.query}")
        elif request.tool not in allowed_tools:
            issues.append(f"Tool unavailable in this run: {request.tool}")
        elif replay is None and request.tool == "check_earnings_expectation" and (
            request.metric is None or (request.metric in GUIDANCE_METRICS and request.fiscal_period is None)
        ):
            issues.append("Earnings comparison requires a metric and guidance also requires a fiscal period.")
        elif replay is None and request.tool == "search_earnings_call" and (
            request.fiscal_period is None or not request.fiscal_period.startswith("Q")
        ):
            issues.append("Earnings-call search requires a reported fiscal quarter.")
        elif not _normalized(request.query) or key in seen_queries:
            issues.append(f"Skipped empty or repeated search: {request.query}")
        else:
            searches.append(request)
            seen_queries.add(key)
            if len(searches) == max_actions:
                break

    investigation = Investigation(hypotheses=list(active.values()), searches=searches)
    return {
        "investigation": investigation,
        "hypothesis_origins": origins,
        "search_results": search_results,
        "warnings": s["warnings"] + issues,
        "trace": s["trace"] + [{"node": node, "round": round_number,
                               "added_hypothesis_ids": added,
                               "retired_hypothesis_ids": sorted(previous.keys() - active.keys()),
                               "issues": issues,
                               "assessed_searches": assessed,
                               "output": investigation.model_dump(mode="json")}],
    }


def build_graph(reasoner: Reasoner, provider: EvidenceProvider, max_rounds: int = 2,
                countercheck: bool = True, *, synthesize: bool = True,
                commentary: MarketCommentarySearch | None = None, earnings_check: bool = False,
                earnings_previews: MarketCommentarySearch | None = None, tools=None, tool_policy=None,
                replay=None, replay_first_action=None, routing_prior=None, tested_attribution=False):
    if not 0 <= max_rounds <= 3:
        raise ValueError("max_rounds must be between 0 and 3")
    if tool_policy in {"gap-aware", "calibrated"} and replay is None:
        raise ValueError("Budgeted routing needs a frozen action menu.")
    if tool_policy == "calibrated":
        if routing_prior is None:
            raise ValueError("Calibrated routing needs a tool reliability profile.")
        routing_prior.check_unseen(replay.case)
    first_replay_packet = replay.action(replay_first_action) if replay and replay_first_action else None
    if replay_first_action is not None and first_replay_packet is None:
        raise ValueError("The specified opening action is absent from the replay tape")

    def accept(case, candidates, existing):
        kept = {e.id: e for e in existing}
        warnings = []
        for e in candidates:
            if e.published_at > case.cutoff_at or (e.updated_at and e.updated_at > case.cutoff_at):
                warnings.append(f"Excluded future evidence: {e.id}")
            elif e.id in kept and kept[e.id] != e:
                warnings.append(f"Conflicting evidence ID ignored: {e.id}")
            else:
                kept[e.id] = e
        return list(kept.values()), warnings

    def validate_event(s):
        c = s["case"]
        p = c.prices
        stock = p.stock_end / p.stock_start - 1
        benchmark = p.benchmark_end / p.benchmark_start - 1
        evidence, warnings = accept(c, provider.initial(c), [])
        return {"metrics": {"stock_return": stock, "benchmark_return": benchmark,
                            "excess_return": stock - benchmark,
                            "benchmark_ticker": p.benchmark_ticker,
                            "price_start_at": p.start_at.isoformat(),
                            "price_end_at": p.end_at.isoformat(),
                            "price_declined": stock < 0},
                "evidence": evidence, "warnings": warnings, "round": 0,
                "new_evidence_ids": [], "hypothesis_origins": {}, "searched_queries": [],
                "search_results": [],
                "trace": [{"node": "validate_event", "evidence_ids": [e.id for e in evidence]}]}

    def verify_earnings(s):
        found, earnings = run_earnings_check(s["case"], reasoner, s["evidence"], earnings_previews)
        evidence, warnings = accept(s["case"], found, s["evidence"])
        return {"earnings": earnings, "evidence": evidence, "warnings": s["warnings"] + warnings,
                "trace": s["trace"] + [{"node": "verify_earnings", "output": earnings}]}

    def earnings_context(s):
        checks = s.get("earnings", {}).get("checks", []) + [
            check for row in s["search_results"] for check in row.get("tool_result", {}).get("checks", [])
        ]
        return {"earnings_checks": checks} if checks else {}

    def apply(s, result, node):
        allowed = {"local_search", "market_commentary"} if not tool_policy or commentary else {"local_search"}
        if tools is not None:
            allowed.update(tools.catalog(s["case"]))
        if replay is not None:
            allowed = {action.request.tool for action in replay.actions}
        return _apply_investigation(s, result, node, allowed_tools=allowed, max_actions=1 if tool_policy else 3,
                                    replay=replay, require_contrast=tool_policy == "contrastive")

    def fixed_requests(s):
        index = s["round"]
        name = FIXED_SEQUENCE[index]
        defaults = ["Compare sector and peer returns", "Check revenue and EPS", "Search the call for the outlook"]
        return [SearchRequest(tool=name, query=defaults[index], reason="Fixed comparison sequence",
                              fiscal_period=reported_period(s["case"]) if index == 2 else None)]

    def call_followup(s, requests, evidence, new_ids):
        if (not tested_attribution or tool_policy or replay is not None or tools is None or not commentary
                or not new_ids or "search_earnings_call" not in tools.catalog(s["case"])):
            return None
        previous = [row for row in s["search_results"] if row["tool"] == "search_earnings_call"]
        if any(row["reason"].startswith("Verify the forward claim in ") for row in previous):
            return None
        period = reported_period(s["case"])
        signal = missing_call_observation(evidence, new_ids) if period else None
        if signal is None:
            return None
        article, measures = signal
        queries = [row["query"] for row in previous if row["fiscal_period"] == period]
        queries.extend(request.query for request in requests
                       if request.tool == "search_earnings_call" and request.fiscal_period == period)
        if any(financial_topics(query).intersection(measures) for query in queries):
            return None
        return SearchRequest(tool="search_earnings_call", fiscal_period=period,
                             query=f"{' '.join(measures)} {article.text}"[:300],
                             reason=f"Verify the forward claim in {article.id} against the issuer's call.")

    def planned_requests(s):
        if first_replay_packet is not None and not s["round"]:
            return [first_replay_packet.request.model_copy(update={
                "action_id": first_replay_packet.id, "reason": "Controlled opening action shared by both policies."
            })], None
        if tool_policy in {"gap-aware", "calibrated"}:
            planned = s["investigation"].searches
            proposal = planned[0] if planned else None
            nomination = proposal.action_id if proposal else None
            menu = [(packet.id, packet.request) for packet in replay.actions]
            remaining = max_rounds - s["round"]
            if tool_policy == "calibrated":
                action_id, decision = choose_calibrated_action(
                    menu, s["search_results"], remaining, routing_prior, nomination,
                )
            else:
                action_id, decision = choose_action(menu, s["search_results"], remaining, nomination)
            if action_id is None:
                return [], decision
            if action_id == nomination:
                return [proposal], decision
            request = replay.action(action_id).request.model_copy(update={
                "action_id": action_id, "reason": "Budgeted selection closes an open evidence question."
            })
            return [request], decision
        if tool_policy == "fixed":
            return fixed_requests(s), None
        if tool_policy == "quant-first" and not s["round"]:
            return [SearchRequest(tool="estimate_abnormal_return", query="Measure the abnormal event return",
                                  reason="Quant-first policy establishes the historical benchmark before follow-up.")], None
        requests = s["investigation"].searches
        if call := call_followup(s, requests, s["evidence"], s["new_evidence_ids"]):
            requests = [call, *requests[:2]]
        return requests, None

    def revise(s, *, critique=False):
        return reasoner.revise(s["case"], s["evidence"], s["metrics"], s["round"],
                               s["investigation"], s["new_evidence_ids"], s["hypothesis_origins"],
                               critique=critique, search_results=s["search_results"], **earnings_context(s))

    def investigate(s):
        if s["round"] and hasattr(reasoner, "revise"):
            try:
                result = revise(s)
            except ModelResponseError as exc:
                result = apply(s, Investigation(), "investigate")
                return {**result, "warnings": result["warnings"] + [f"Revision retained prior hypotheses: {exc}"]}
        else:
            result = reasoner.investigate(s["case"], s["evidence"], s["metrics"], s["round"], **earnings_context(s))
        return apply(s, result, "investigate")

    def retrieve(s):
        writer = get_stream_writer()
        round_number = s["round"] + 1
        candidates = []
        tool_results = []
        commentary_attempts = []
        matched_filing_ids = []
        observed_ids = {item.id for item in s["evidence"]}
        filing_budget = 2
        requests, routing_decision = planned_requests(s)
        requests = list(requests)

        def collect_results(request):
            nonlocal filing_budget
            tool_result = {}
            filing = []
            if replay is not None:
                action = replay.action(request.action_id)
                found, attempts, tool_result = action.evidence, action.attempts, action.result
            elif request.tool == "local_search":
                found, attempts = provider.search(s["case"], request.query), []
                if request.time_window == "pre_event_expectations":
                    found = [item for item in found if item.published_at < s["case"].event_at]
            elif request.tool in SPECIALIZED_TOOLS:
                found, tool_result = tools.execute(s["case"], request, s["evidence"]) if tools else (
                    [], {"status": "not_configured"})
                attempts = tool_result.get("lookup_attempts", [])
            elif commentary is not None:
                found, attempts = commentary.search(s["case"], request)
                if tested_attribution and request.time_window == "reaction" and filing_budget:
                    filing = find_filing_context(s["case"], found, observed_ids, filing_budget)
                    found = [*found, *filing]
                    filing_budget -= len(filing)
            else:
                found = []
                attempts = [{"channel": "market_commentary", "status": "not_configured",
                             "time_window": request.time_window, "evidence_ids": []}]
            candidates.append(found)
            observed_ids.update(item.id for item in found)
            matched_filing_ids.append([item.id for item in filing])
            tool_results.append(visible_tool_result(tool_result))
            commentary_attempts.extend({"query": request.query, "hypothesis_id": request.hypothesis_id, **attempt}
                                       for attempt in attempts)
            return found, attempts, tool_result

        def collect(request):
            start = perf_counter()
            details = {"request_id": f"R{round_number}-Q{len(candidates) + 1}", "round": round_number,
                       "query": request.query[:500], "reason": request.reason[:400],
                       "hypothesis_id": request.hypothesis_id, "test": request.test, "metric": request.metric,
                       "fiscal_period": request.fiscal_period, "time_window": request.time_window}
            event = {"node": "retrieve", "label": request.tool}
            writer({**event, "kind": "tool_started", "details": details})
            try:
                found, attempts, result = collect_results(request)
            except Exception as exc:
                writer({**event, "kind": "tool_failed", "details": {
                    **details, "duration": perf_counter() - start, "error_type": type(exc).__name__}})
                raise
            writer({**event, "kind": "tool_finished", "details": {
                **details, "duration": perf_counter() - start, "evidence_ids": list(dict.fromkeys(e.id for e in found)),
                "status": result.get("status") or ("found" if found else "no_evidence"),
                "attempts": [{"channel": attempt.get("channel"), "status": attempt.get("status")}
                             for attempt in attempts]}})

        for request in requests:
            collect(request)
        if not tool_policy and len(requests) < 3:
            interim, _ = accept(s["case"], [item for found in candidates for item in found], s["evidence"])
            prior_ids = {item.id for item in s["evidence"]}
            fresh_ids = [item.id for item in interim if item.id not in prior_ids]
            if call := call_followup(s, requests, interim, fresh_ids):
                requests.append(call)
                collect(call)
        evidence, warnings = accept(s["case"], [item for found in candidates for item in found], s["evidence"])
        accepted = {item.id: item for item in evidence}
        old_ids = {item.id for item in s["evidence"]}
        new_ids = [item.id for item in evidence if item.id not in old_ids]
        active = {h.id: h for h in s["investigation"].hypotheses}
        results = []
        for index, (request, found, tool_result) in enumerate(zip(requests, candidates, tool_results), start=1):
            ids = list(dict.fromkeys(item.id for item in found if accepted.get(item.id) == item))
            new = [id_ for id_ in ids if id_ not in old_ids]
            hypothesis = active.get(request.hypothesis_id)
            condition = getattr(hypothesis, f"{request.test}_test", None) if request.test else None
            awaiting_assessment = bool(new) or bool(ids and tool_result.get("status") == "compared")
            results.append({"id": f"R{round_number}-Q{index}", **request.model_dump(mode="json"),
                            "condition": condition, "evidence_ids": ids, "new_evidence_ids": new,
                            "result": "pending" if awaiting_assessment else "no_new_evidence",
                            **({"matched_filing_ids": matched_filing_ids[index - 1]} if matched_filing_ids[index - 1]
                               else {}),
                            **({"routing_decision": routing_decision} if routing_decision is not None else {}),
                            **({"tool_result": tool_result} if tool_result else {})})
        return {"evidence": evidence, "warnings": s["warnings"] + warnings,
                "retrieved_new": bool(new_ids), "new_evidence_ids": new_ids,
                "search_results": s["search_results"] + results,
                "searched_queries": s["searched_queries"] + [_search_key(r) for r in requests],
                "round": round_number, "trace": s["trace"] + [{
                    "node": "retrieve", "round": round_number, "queries": [r.query for r in requests],
                    "requests": [r.model_dump(mode="json") for r in requests], "search_results": results,
                    "commentary_attempts": commentary_attempts,
                    "evidence_ids": [e.id for e in evidence], "new_evidence_ids": new_ids}]}

    def review(s):
        known = {e.id for e in s["evidence"]}
        issues = list(s["warnings"])
        hypotheses = []
        seen_ids = set()
        for original in s["investigation"].hypotheses:
            h = original.model_copy(deep=True)
            if h.id in seen_ids:
                issues.append(f"Duplicate hypothesis ID: {h.id}")
            seen_ids.add(h.id)
            unknown = (set(h.supporting_ids) | set(h.opposing_ids)) - known
            if unknown:
                issues.append(f"{h.id}: removed unknown citations {sorted(unknown)}")
            h.supporting_ids = sorted(set(h.supporting_ids) & known)
            h.opposing_ids = sorted(set(h.opposing_ids) & known)
            overlap = set(h.supporting_ids) & set(h.opposing_ids)
            if overlap:
                issues.append(f"{h.id}: same evidence cited on both sides {sorted(overlap)}")
            hypotheses.append(h)
        reviewed = Investigation(hypotheses=hypotheses)
        pending = bool(s["investigation"].searches)
        if s.get("retrieved_new") is False:
            issues.append("The final search found no new evidence available by the cutoff.")
        elif pending:
            issues.append("Search requests remain unexecuted at the investigation round limit.")
        if not countercheck:
            issues.append("Countercheck ablation: citation validation only; no semantic critique.")
        return {"investigation": reviewed, "audit": {
            "issues": issues, "citation_ids_valid": not any("unknown citations" in x for x in issues),
            "semantic_support_verified": False,
            "unexecuted_searches": [r.model_dump(mode="json") for r in s["investigation"].searches]
            if pending and s.get("retrieved_new") is not False else [],
            "note": "Citation existence is checked in code; entailment and causality need human review."},
            "trace": s["trace"] + [{"node": "review", "issues": issues}]}

    def critique(s):
        # A distinct prompt sees hypotheses + evidence and can request disconfirming searches.
        if hasattr(reasoner, "critique"):
            try:
                if s["round"] and hasattr(reasoner, "revise"):
                    result = revise(s, critique=True)
                else:
                    result = reasoner.critique(s["case"], s["evidence"], s["metrics"], s["investigation"],
                                              **earnings_context(s))
            except ModelResponseError as exc:
                issue = f"Countercheck retained prior hypotheses: {exc}"
                return {"warnings": s["warnings"] + [issue],
                        "trace": s["trace"] + [{"node": "countercheck", "round": s["round"], "issues": [issue],
                                                "output": s["investigation"].model_dump(mode="json")}]}
            return apply(s, result, "countercheck")
        return {"trace": s["trace"] + [{"node": "countercheck", "note": "Reasoner has no critique method"}]}

    def conclude(s):
        investigation = s["investigation"]
        support_by_id = {h.id: set(h.supporting_ids) - set(h.opposing_ids)
                         for h in investigation.hypotheses}
        issue = None
        attribution = None
        context = earnings_context(s)
        if tool_policy:
            context["tool_results"] = s["search_results"]
        if not s["metrics"]["price_declined"]:
            conclusion = Conclusion(status="not_applicable",
                                    summary="No price decline occurred in the observation window.")
        elif not synthesize:
            conclusion = Conclusion(status="not_applicable",
                                    summary="The single-call baseline skips comparative synthesis.")
        elif tested_attribution and hasattr(reasoner, "assess_attribution"):
            try:
                assessment = reasoner.assess_attribution(s["case"], s["evidence"], s["metrics"],
                                                         investigation, **context)
                conclusion, attribution = decide_attribution(s["case"], s["evidence"], investigation, assessment)
                if (pairs := pairs_for_review(attribution)) and hasattr(reasoner, "review_attribution_pairs"):
                    try:
                        judgments = reasoner.review_attribution_pairs(s["case"], pairs)
                    except RuntimeError:
                        judgments = PairReview(judgments=[])
                        issue = "Semantic pair review unavailable; unreviewed pairs do not qualify a lead."
                    conclusion, attribution = decide_attribution(s["case"], s["evidence"], investigation,
                                                                 assessment, judgments)
            except RuntimeError:
                issue = "Attribution assessment failed; the reviewed hypotheses are retained."
                conclusion = Conclusion(status="inconclusive", summary=issue,
                                        key_gap="A validated comparison of the reviewed mechanisms.")
        elif not any(support_by_id.values()):
            conclusion = Conclusion(
                status="inconclusive",
                summary="No reviewed explanation has a citation listed as support alone.",
                key_gap="Contemporaneous evidence that could support or rule out a candidate explanation.",
            )
        else:
            try:
                conclusion = reasoner.conclude(
                    s["case"], s["evidence"], s["metrics"], investigation, **context
                ) if hasattr(reasoner, "conclude") else None
            except RuntimeError:
                conclusion = None
                issue = "Conclusion synthesis failed; the reviewed hypotheses are retained."
            if conclusion is not None:
                known = {e.id for e in s["evidence"]}
                cited = set(conclusion.evidence_ids)
                if (conclusion.status == "not_applicable" or not cited <= known
                        or not cited.intersection(support_by_id.get(conclusion.hypothesis_id, ()))):
                    conclusion = None
                    issue = "Conclusion rejected: invalid hypothesis or evidence reference."
            if conclusion is None:
                conclusion = Conclusion(
                    status="inconclusive",
                    summary="No validated comparative conclusion is available. See the reviewed candidates.",
                    key_gap="Compare the leading candidates using their remaining evidence gaps.",
                )
        audit = s["audit"]
        if issue:
            audit = {**audit, "issues": audit["issues"] + [issue]}
        return {"conclusion": conclusion, "audit": audit, "trace": s["trace"] + [
            {"node": "conclude", "output": conclusion.model_dump(mode="json"), "issue": issue}
        ], **({"attribution": attribution} if attribution is not None else {})}

    def route(s):
        return "retrieve" if s["round"] < max_rounds and planned_requests(s)[0] else "review"

    def after_retrieval(s):
        can_replan = hasattr(reasoner, "revise") and s["round"] < max_rounds
        pending = any(row["result"] == "pending" for row in s["search_results"])
        return "investigate" if s["retrieved_new"] or pending or can_replan else "review"

    graph = StateGraph(State)
    for name, node in [("validate_event", validate_event), ("investigate", investigate),
                       ("retrieve", retrieve), ("countercheck", critique), ("review", review),
                       ("conclude", conclude)]:
        graph.add_node(name, node)
    graph.add_edge(START, "validate_event")
    first_investigation_node = "investigate"
    if earnings_check:
        graph.add_node("verify_earnings", verify_earnings)
        graph.add_edge("verify_earnings", "investigate")
        first_investigation_node = "verify_earnings"
    graph.add_conditional_edges(
        "validate_event", lambda s: first_investigation_node if s["metrics"]["price_declined"] else "review",
        [first_investigation_node, "review"],
    )
    if countercheck:
        graph.add_edge("investigate", "countercheck")
        graph.add_conditional_edges("countercheck", route, ["retrieve", "review"])
    else:
        graph.add_conditional_edges("investigate", route, ["retrieve", "review"])
    graph.add_conditional_edges(
        "retrieve", after_retrieval,
        ["investigate", "review"],
    )
    graph.add_edge("review", "conclude")
    graph.add_edge("conclude", END)
    return graph.compile()
