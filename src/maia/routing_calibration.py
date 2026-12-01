"""Fit a replay tool reliability profile using only previously observed responses."""

import argparse
import hashlib
import json
from collections import Counter
from datetime import timezone
from pathlib import Path
from statistics import mean
from typing import Annotated, Literal

from pydantic import Field

from .models import Record
from .replay import ReplayTape
from .routing import capabilities, observed_capabilities

Level = Annotated[int, Field(ge=1, le=3)]


def case_key(case):
    return f"{case.ticker.upper()}@{case.event_at.astimezone(timezone.utc).isoformat()}"


def capability_key(request):
    return ":".join((request.tool, *sorted(capabilities(request))))


class ObservedOutcome(Record):
    levels: dict[str, Level]
    count: int = Field(gt=0)


class RoutingPrior(Record):
    version: Literal[1] = 1
    training_cases: list[str] = Field(min_length=1)
    training_tapes: list[str] = Field(min_length=1)
    outcomes: dict[str, list[ObservedOutcome]]

    def digest(self):
        data = json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(data.encode()).hexdigest()

    def check_unseen(self, case):
        if case_key(case) in self.training_cases:
            raise ValueError("A calibrated policy must be scored on a different event from its training tapes")

    def distribution(self, request):
        upper = capabilities(request)
        counts = Counter({(): 1, tuple(sorted(upper.items())): 1})
        for outcome in self.outcomes.get(capability_key(request), []):
            if any(level > upper.get(key, 0) for key, level in outcome.levels.items()):
                raise ValueError("Reliability profile outcome exceeds an action capability")
            counts[tuple(sorted(outcome.levels.items()))] += outcome.count
        total = counts.total()
        return [(dict(levels), count / total) for levels, count in sorted(counts.items())]


def fit_prior(tapes):
    seen_cases = set()
    digests = []
    counts = {}
    for tape in tapes:
        identity = case_key(tape.case)
        if identity in seen_cases:
            raise ValueError(f"Calibration includes repeated event {identity}")
        if any(action.result.get("status") == "unavailable" for action in tape.actions):
            raise ValueError("Injected outages cannot be used as normal service observations")
        seen_cases.add(identity)
        digests.append(tape.digest())
        for action in tape.actions:
            profile = observed_capabilities(action.request, {
                "evidence_ids": [item.id for item in action.evidence], "tool_result": action.result,
            })
            counter = counts.setdefault(capability_key(action.request), Counter())
            counter[tuple(sorted(profile.items()))] += 1
    return RoutingPrior(
        training_cases=sorted(seen_cases), training_tapes=sorted(digests),
        outcomes={key: [ObservedOutcome(levels=dict(levels), count=count)
                        for levels, count in sorted(counter.items())]
                  for key, counter in sorted(counts.items())},
    )


def score_prior(prior, tapes):
    """Score every offered action, including actions that no policy selected."""
    observations = {}
    seen_events = set()
    for tape in tapes:
        prior.check_unseen(tape.case)
        identity = case_key(tape.case)
        if identity in seen_events:
            raise ValueError(f"Reliability evaluation includes repeated event {identity}")
        seen_events.add(identity)
        for action in tape.actions:
            if action.result.get("status") == "unavailable":
                raise ValueError("Evaluate ordinary service reliability separately from injected outages")
            request = action.request
            upper = capabilities(request)
            probability = sum(p for levels, p in prior.distribution(request) if levels == upper)
            hit = observed_capabilities(request, {
                "evidence_ids": [item.id for item in action.evidence], "tool_result": action.result,
            }) == upper
            observations.setdefault(capability_key(request), []).append((probability, hit))
    return {
        "events": sorted(seen_events), "profile_digest": prior.digest(),
        "capabilities": {
            key: {
                "opportunities": len(rows), "full_outcomes": sum(hit for _, hit in rows),
                "mean_predicted_probability": mean(prob for prob, _ in rows),
                "brier": mean((prob - hit) ** 2 for prob, hit in rows),
                "neutral_brier": mean((0.5 - hit) ** 2 for _, hit in rows),
            }
            for key, rows in sorted(observations.items())
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tape", type=Path, action="append", required=True)
    parser.add_argument("--evaluate-profile", type=Path, help="Score a fitted profile on distinct tapes instead of fitting")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    tapes = (ReplayTape.model_validate_json(path.read_text(encoding="utf-8-sig")) for path in args.tape)
    if args.evaluate_profile:
        prior = RoutingPrior.model_validate_json(args.evaluate_profile.read_text(encoding="utf-8-sig"))
        result = score_prior(prior, tapes)
        message = f"Scored {len(result['capabilities'])} capabilities on {len(result['events'])} untouched events"
    else:
        prior = fit_prior(tapes)
        result = prior.model_dump(mode="json")
        message = f"Fitted {len(prior.outcomes)} capabilities on {len(prior.training_cases)} events"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(message)


if __name__ == "__main__":
    main()
