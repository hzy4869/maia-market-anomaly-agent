"""Budgeted routing over evidence capabilities, without inspecting future responses."""

from functools import lru_cache
from itertools import combinations


def capabilities(request):
    """Upper bounds on coverage, with 3 for direct numeric verification and 1 for context."""
    tool = request.tool
    if tool == "estimate_abnormal_return":
        return {"abnormal_move": 3}
    if tool == "compare_peer_returns":
        return {"abnormal_move": 1, "sector_breadth": 1}
    if tool == "check_earnings_expectation":
        question = ("guidance_surprise" if request.metric in
                    {"capex", "operating_expenses", "gross_margin", "revenue_guidance"}
                    else "reported_surprise")
        return {question: 3}
    if tool == "market_commentary":
        return {"prior_narrative" if request.time_window == "pre_event_expectations" else "reaction_context": 1}
    if tool == "search_earnings_call":
        return {"management_explanation": 1}
    return {"filing_context": 1}


def observed_capabilities(request, row):
    if not row.get("evidence_ids"):
        return {}
    profile = capabilities(request)
    result = row.get("tool_result", {})
    tool = request.tool
    if tool == "estimate_abnormal_return":
        selected = result.get("selected_model")
        if result.get("status") == "compared" and selected in result.get("models", {}):
            return profile
        return {}
    if tool == "compare_peer_returns":
        levels = {}
        if result.get("stock_minus_sector") is not None:
            levels["abnormal_move"] = 1
        if result.get("stock_minus_peer_median") is not None:
            levels["sector_breadth"] = 1
        return levels
    if tool == "check_earnings_expectation":
        if result.get("status") == "compared":
            return profile
        if result.get("observations"):
            return dict.fromkeys(profile, 1)
        return {}
    return profile


def _union(profiles):
    coverage = {}
    for profile in profiles:
        for question, level in profile.items():
            coverage[question] = max(coverage.get(question, 0), level)
    return coverage


def choose_action(menu, seen, remaining, nomination=None):
    """Return the next ID and a decision record using request metadata and observed results only."""
    by_id = dict(menu)
    completed = {row["action_id"]: row for row in seen if row.get("action_id") in by_id}
    current = _union(observed_capabilities(by_id[id_], row) for id_, row in completed.items())
    pending = {id_: capabilities(request) for id_, request in menu if id_ not in completed}
    rows = []
    base = sum(current.values())
    for id_, profile in pending.items():
        first = _union([current, profile])
        immediate = sum(first.values()) - base
        if immediate == 0 or remaining < 1:
            continue
        others = [candidate for key, candidate in pending.items() if key != id_]
        best = max(sum(_union([first, *rest]).values()) - base for rest in
                   combinations(others, min(remaining - 1, len(others))))
        rows.append({"action_id": id_, "capacity": profile, "immediate_gain": immediate,
                     "achievable_gain": best, "model_nominated": id_ == nomination})
    rows.sort(key=lambda row: (-row["achievable_gain"], -row["immediate_gain"], not row["model_nominated"],
                               row["action_id"]))
    selected = rows[0]["action_id"] if rows else None
    return selected, {"remaining": remaining, "coverage_before": current, "selected": selected,
                      "model_nomination": nomination, "candidates": rows}


def choose_calibrated_action(menu, seen, remaining, prior, nomination=None, *, credit_partial_earnings=False):
    """Optimize the expected coverage of a policy that can react after each response."""
    def credited(levels):
        if credit_partial_earnings:
            return levels
        return {key: value for key, value in levels.items()
                if key not in {"reported_surprise", "guidance_surprise"} or value == 3}

    completed = {row["action_id"]: row for row in seen}
    current = _union(observed_capabilities(request, completed[id_]) for id_, request in menu if id_ in completed)
    verified = credited(current)
    profiles = {id_: [(credited(levels), prob) for levels, prob in prior.distribution(request)]
                for id_, request in menu if id_ not in completed}
    avail = tuple(sorted(profiles))

    @lru_cache(maxsize=None)
    def continuation(actions, coverage, budget):
        if budget <= 0 or not actions:
            return 0.0
        return max(expected(id_, actions, coverage, budget) for id_ in actions)

    def expected(id_, actions, coverage, budget):
        others = tuple(candidate for candidate in actions if candidate != id_)
        before = dict(coverage)
        start = sum(before.values())
        result = 0.0
        for level, probability in profiles[id_]:
            after = _union([before, level])
            result += probability * (sum(after.values()) - start
                                     + continuation(others, tuple(sorted(after.items())), budget - 1))
        return result

    rows = []
    coverage = tuple(sorted(verified.items()))
    for id_ in avail if remaining > 0 else ():
        immediate = expected(id_, avail, coverage, 1)
        if immediate <= 0:
            continue
        rows.append({
            "action_id": id_, "expected_immediate_gain": round(immediate, 6),
            "expected_gain": round(expected(id_, avail, coverage, remaining), 6),
            "probability_of_progress": round(sum(prob for levels, prob in profiles[id_]
                                                 if _union([verified, levels]) != verified), 6),
            "model_nominated": id_ == nomination,
        })
    rows.sort(key=lambda row: (-row["expected_gain"], -row["expected_immediate_gain"],
                               not row["model_nominated"], row["action_id"]))
    selected = rows[0]["action_id"] if rows else None
    return selected, {"remaining": remaining, "coverage_before": current, "selected": selected,
                      "credited_before": verified, "model_nomination": nomination, "candidates": rows,
                      "policy": "calibrated"}
