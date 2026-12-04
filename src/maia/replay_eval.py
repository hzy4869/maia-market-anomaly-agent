"""Audit frozen replay runs and score externally annotated evidence targets."""

import argparse
import json
from itertools import combinations
from pathlib import Path
from statistics import mean

from pydantic import Field

from .models import Case, Evidence, Record
from .replay import ReplayTape, visible_tool_result
from .routing import choose_action, choose_calibrated_action
from .routing_calibration import RoutingPrior


class EvidenceTarget(Record):
    question: str = Field(min_length=1)
    evidence_ids: set[str] = Field(min_length=1)


def attainable_targets(tape, targets, budget, opening):
    """Hindsight upper bound for evaluation. Never used by the policy."""
    anchor = {item.id for item in tape.action(opening).evidence} if opening else set()
    other = [{item.id for item in action.evidence} for action in tape.actions if action.id != opening]
    remaining = min(len(other), budget - bool(opening))
    return max(sum(target.evidence_ids <= anchor.union(*group) for target in targets)
               for group in combinations(other, remaining))


def score_run(tape, targets, state):
    config = state["config"]
    if config.get("replay_digest") != tape.digest() or Case.model_validate(state["case"]) != tape.case:
        raise ValueError("Run and tape identity do not match")
    ledger = {item.id: item for item in map(Evidence.model_validate, state["evidence"])}
    prior = None
    if config["tool_policy"] == "calibrated":
        prior = RoutingPrior.model_validate(config["routing_prior"])
        prior.check_unseen(tape.case)
    menu_evidence_ids = {e.id for action in tape.actions for e in action.evidence}
    for target in targets:
        if not target.evidence_ids <= menu_evidence_ids:
            raise ValueError(f"Target is unavailable in this scenario: {target.question}")
    rows = state["search_results"]
    budget = config["max_rounds"]
    if not 1 <= budget <= 3:
        raise ValueError("Replay scoring requires an action budget between one and three")
    if len(rows) > budget:
        raise ValueError("Run exceeded its tool-action budget")
    opening = config.get("replay_first_action")
    if opening is not None and (not rows or rows[0].get("action_id") != opening):
        raise ValueError("Run did not execute the shared opening action")
    first_target_step, first_outage, acquired_at_outage = None, None, None
    acquired, actions = set(), []
    menu = [(packet.id, packet.request) for packet in tape.actions]
    for index, row in enumerate(rows, start=1):
        action = tape.action(row.get("action_id"))
        if action is None or action.id in actions:
            raise ValueError("Run contains an unknown or repeated action")
        if ([e.id for e in action.evidence] != row["evidence_ids"]
                or any(ledger.get(e.id) != e for e in action.evidence)
                or row.get("tool_result", {}) != visible_tool_result(action.result)):
            raise ValueError(f"Frozen response mismatch for {action.id}")
        if config["tool_policy"] in {"gap-aware", "calibrated"} and (opening is None or index > 1):
            routing = row.get("routing_decision", {})
            if prior is None:
                chosen, verified = choose_action(menu, rows[:index - 1], budget - index + 1,
                                                 routing.get("model_nomination"))
            else:
                chosen, verified = choose_calibrated_action(
                    menu, rows[:index - 1], budget - index + 1, prior, routing.get("model_nomination"),
                )
            if chosen != action.id or verified != routing:
                raise ValueError(f"Routing decision cannot be reproduced from observed evidence for {action.id}")
        actions.append(action.id)
        acquired.update(row["evidence_ids"])
        if first_outage is None and action.result.get("status") == "unavailable":
            first_outage = index
            acquired_at_outage = acquired.copy()
        if first_target_step is None and any(target.evidence_ids <= acquired for target in targets):
            first_target_step = index
    conclusion_ids = set(state["conclusion"]["evidence_ids"])
    initial = {item.id: item for item in tape.case.evidence
               if item.id in tape.case.positive_evidence_ids and
               (item.updated_at is None or item.updated_at <= tape.case.cutoff_at)}
    if set(ledger) != set(initial) | acquired or any(ledger.get(id_) != item for id_, item in initial.items()):
        raise ValueError("Run evidence includes an unexecuted packet or omits initial evidence")
    if not conclusion_ids <= ledger.keys():
        raise ValueError("Conclusion cited evidence outside the observed ledger")
    model_usage = state.get("model_usage", [])
    return {
        "policy": config["tool_policy"], "model": config["model"], "budget": config["max_rounds"],
        "routing_prior_digest": prior.digest() if prior else None,
        "countercheck": config["countercheck"], "actions": actions,
        "opening_action": opening,
        "first_target_step": first_target_step, "first_outage_step": first_outage,
        "recovered_after_outage": (any(target.evidence_ids <= acquired and
                                       not target.evidence_ids <= acquired_at_outage for target in targets)
                                   if acquired_at_outage is not None else None),
        "target_count": len(targets),
        "attainable_targets": attainable_targets(tape, targets, budget, opening),
        "acquired_targets": [target.question for target in targets if target.evidence_ids <= acquired],
        "cited_targets": [target.question for target in targets if target.evidence_ids <= conclusion_ids],
        "conclusion_status": state["conclusion"]["status"],
        "unresolved_earnings_calls": sum(row["tool"] == "check_earnings_expectation" and
                                       row.get("tool_result", {}).get("status") != "compared" for row in rows),
        "input_tokens": sum(row["input_tokens"] for row in model_usage),
        "output_tokens": sum(row["output_tokens"] for row in model_usage),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True,
                        help="JSON map of scenario names to tape paths and evidence targets")
    parser.add_argument("--runs", type=Path, required=True, help="Directory with runs grouped by scenario")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8-sig"))
    scores = []
    for scenario, entry in manifest.items():
        tape = ReplayTape.model_validate_json(
            (args.manifest.parent / entry["tape"]).read_text(encoding="utf-8-sig")
        )
        targets = [EvidenceTarget.model_validate(item) for item in entry["targets"]]
        states = sorted((args.runs / scenario).rglob("state.json"))
        if not states:
            raise ValueError(f"No runs found for {scenario}")
        for path in states:
            s = json.loads(path.read_text(encoding="utf-8-sig"))
            scores.append({"scenario": scenario, "source": str(path), **score_run(tape, targets, s)})
    policies = sorted({row["policy"] for row in scores})
    strata = {policy: sorted((row["scenario"], row["model"], row["budget"], row["countercheck"],
                              row["opening_action"] or "")
                             for row in scores if row["policy"] == policy) for policy in policies}
    if len({tuple(values) for values in strata.values()}) != 1:
        raise ValueError("Policies do not have balanced scenario, model and budget strata")
    summary = {}
    for policy in policies:
        rows = [item for item in scores if item["policy"] == policy]
        if len({row["routing_prior_digest"] for row in rows}) != 1:
            raise ValueError("All runs under a policy must use the same reliability profile")
        targets = sum(row["target_count"] for row in rows)
        if not targets:
            raise ValueError("At least one evidence target is required per policy")
        summary[policy] = {
            "runs": len(rows), "target_opportunities": targets,
            "attainable_targets": sum(row["attainable_targets"] for row in rows),
            "acquired": sum(len(row["acquired_targets"]) for row in rows),
            "cited": sum(len(row["cited_targets"]) for row in rows),
            "runs_with_target_on_first_call": sum(row["first_target_step"] == 1 for row in rows),
            "runs_exposed_to_outage": sum(row["first_outage_step"] is not None for row in rows),
            "runs_with_budget_after_outage": sum(row["first_outage_step"] is not None
                                                  and row["first_outage_step"] < row["budget"] for row in rows),
            "runs_recovered_after_outage": sum(row["recovered_after_outage"] is True for row in rows),
            "mean_actions": mean(len(row["actions"]) for row in rows),
            "unresolved_earnings_calls": sum(row["unresolved_earnings_calls"] for row in rows),
            "mean_model_tokens": mean(row["input_tokens"] + row["output_tokens"] for row in rows),
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"summary": summary, "runs": scores}, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
