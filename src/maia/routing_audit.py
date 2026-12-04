"""Compare routing decisions on later sealed events without making model calls."""

import argparse
import json
from pathlib import Path

from .replay import ReplayTape, visible_tool_result
from .replay_eval import EvidenceTarget, attainable_targets
from .routing import choose_action, choose_calibrated_action
from .routing_calibration import fit_prior, score_prior


def replay_scheduler(tape, targets, budget, schedule):
    menu = [(action.id, action.request) for action in tape.actions]
    seen = []
    for remaining in range(budget, 0, -1):
        action_id, decision = schedule(menu, seen, remaining)
        if action_id is None:
            break
        action = tape.action(action_id)
        seen.append({
            "action_id": action.id, "tool_result": visible_tool_result(action.result),
            "evidence_ids": [item.id for item in action.evidence], "decision": decision,
        })
    acquired = {id_ for row in seen for id_ in row["evidence_ids"]}
    return {
        "actions": [row["action_id"] for row in seen],
        "decisions": [row["decision"] for row in seen],
        "acquired_targets": [target.question for target in targets if target.evidence_ids <= acquired],
        "unresolved_earnings_calls": sum(
            tape.action(row["action_id"]).request.tool == "check_earnings_expectation"
            and row["tool_result"].get("status") != "compared" for row in seen
        ),
    }


def compare_schedulers(training, scenarios, budgets):
    """Require the latest training evidence cutoff to precede every evaluation event."""
    if not training or not scenarios:
        raise ValueError("Provide training tapes and held-out scenarios")
    if not budgets or any(not 1 <= budget <= 3 for budget in budgets):
        raise ValueError("Provide budgets between one and three actions")
    training_cutoff = max(tape.case.cutoff_at for tape in training)
    if any(tape.case.event_at <= training_cutoff for tape, _ in scenarios.values()):
        raise ValueError("Training tape cutoff must precede every holdout event")

    prior = fit_prior(training)
    diagnostic = score_prior(prior, [tape for tape, _ in scenarios.values()])
    policies = {
        "gap-aware": choose_action,
        "calibrated-partial": lambda menu, seen, budget: choose_calibrated_action(
            menu, seen, budget, prior, credit_partial_earnings=True,
        ),
        "calibrated": lambda menu, seen, budget: choose_calibrated_action(menu, seen, budget, prior),
    }
    runs = []
    for scenario, (tape, targets) in scenarios.items():
        available = {item.id for action in tape.actions for item in action.evidence}
        if not targets or any(not target.evidence_ids <= available for target in targets):
            raise ValueError(f"Every target must have evidence in its sealed menu: {scenario}")
        for budget in sorted(set(budgets)):
            ceiling = attainable_targets(tape, targets, budget, None)
            for name, schedule in policies.items():
                runs.append({
                    "scenario": scenario, "policy": name, "budget": budget,
                    "targets": len(targets), "attainable": ceiling,
                    **replay_scheduler(tape, targets, budget, schedule),
                })

    summary = {}
    for budget in sorted(set(budgets)):
        summary[budget] = {}
        for name in policies:
            rows = [row for row in runs if row["budget"] == budget and row["policy"] == name]
            summary[budget][name] = {
                "acquired": sum(len(row["acquired_targets"]) for row in rows),
                "target_opportunities": sum(row["targets"] for row in rows),
                "attainable_targets": sum(row["attainable"] for row in rows),
                "unresolved_earnings_calls": sum(row["unresolved_earnings_calls"] for row in rows),
            }
    return {
        "training_cutoff": training_cutoff.isoformat(), "training_events": prior.training_cases,
        "holdout_probability_diagnostic": diagnostic, "summary": summary, "runs": runs,
    }


def load_tape(path):
    return ReplayTape.model_validate_json(path.read_text(encoding="utf-8-sig"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, action="append", required=True)
    parser.add_argument("--manifest", type=Path, required=True, help="Held-out replay_eval manifest")
    parser.add_argument("--budget", type=int, action="append", choices=(1, 2, 3))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8-sig"))
    scenarios = {
        name: (load_tape(args.manifest.parent / entry["tape"]),
               [EvidenceTarget.model_validate(target) for target in entry["targets"]])
        for name, entry in manifest.items()
    }
    result = compare_schedulers([load_tape(path) for path in args.train], scenarios, args.budget or [1, 2, 3])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
