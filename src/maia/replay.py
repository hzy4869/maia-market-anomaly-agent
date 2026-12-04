"""Seal accepted tool responses for controlled MAIA routing experiments."""

import argparse
import hashlib
import json
from pathlib import Path

from pydantic import Field, model_validator

from .models import Case, Evidence, Record, SearchRequest


def visible_tool_result(result):
    """Keep raw, potentially unverified preview excerpts out of the investigation state."""
    return {key: value for key, value in result.items() if key != "preview_sources"}


class ReplayAction(Record):
    id: str = Field(pattern=r"^[a-z][a-z0-9_-]{0,39}$")
    request: SearchRequest
    evidence: list[Evidence]
    result: dict = Field(default_factory=dict)
    attempts: list[dict] = Field(default_factory=list)


class ReplayTape(Record):
    version: int = Field(default=1, ge=1, le=1)
    case: Case
    actions: list[ReplayAction] = Field(min_length=1, max_length=32)

    @model_validator(mode="after")
    def validate_tape(self):
        ids = set()
        evidence = {item.id: item for item in self.case.evidence}
        for action in self.actions:
            if action.id in ids:
                raise ValueError(f"Duplicate action {action.id}")
            ids.add(action.id)
            if len({item.id for item in action.evidence}) != len(action.evidence):
                raise ValueError(f"Duplicate evidence within action {action.id}")
            for item in action.evidence:
                if (item.published_at.utcoffset() is None or item.published_at > self.case.cutoff_at
                        or (item.updated_at is not None and (item.updated_at.utcoffset() is None
                            or item.updated_at > self.case.cutoff_at))):
                    raise ValueError(f"Action {action.id} contains evidence outside the case cutoff")
                if (action.request.tool in {"local_search", "market_commentary"}
                        and action.request.time_window == "pre_event_expectations"
                        and max(item.updated_at or item.published_at, item.published_at) >= self.case.event_at):
                    raise ValueError(f"Action {action.id} contains pre-event evidence unavailable at disclosure")
                if item.id in evidence and evidence[item.id] != item:
                    raise ValueError(f"Conflicting evidence {item.id} across tape packets")
                evidence[item.id] = item
        return self

    def menu(self):
        return [{"action_id": item.id, "tool": item.request.tool, "query": item.request.query,
                 "time_window": item.request.time_window, "metric": item.request.metric,
                 "fiscal_period": item.request.fiscal_period} for item in self.actions]

    def action(self, action_id):
        return next((item for item in self.actions if item.id == action_id), None)

    def digest(self):
        payload = json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode()).hexdigest()


def export_tape(entries):
    case = None
    actions = []
    for entry in entries:
        name, separator, source = entry.partition("=")
        path, hashmark, call_id = source.rpartition("#")
        if not separator or not hashmark or not path or not call_id:
            raise ValueError("Entry must use ACTION=path/to/state.json#R1-Q1")
        state = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        entry_case = Case.model_validate(state["case"])
        if case is not None and case != entry_case:
            raise ValueError(f"Case mismatch in {path}")
        case = entry_case
        row = next((row for row in state["search_results"] if row["id"] == call_id), None)
        if row is None:
            raise ValueError(f"{call_id} was not executed in {path}")
        ledger = {item["id"]: item for item in state["evidence"]}
        attempts = [
            {key: value for key, value in attempt.items() if key not in {"query", "hypothesis_id"}}
            for step in state["trace"] if any(item["id"] == call_id for item in step.get("search_results", []))
            for attempt in step.get("commentary_attempts", [])
            if attempt.get("query") == row["query"] and attempt.get("hypothesis_id") == row.get("hypothesis_id")
        ]
        actions.append(ReplayAction(
            id=name, request=SearchRequest.model_validate({
                key: row[key] for key in SearchRequest.model_fields
                if key in row and key not in {"hypothesis_id", "test", "action_id", "contrast"}
            }),
            evidence=[Evidence.model_validate(ledger[item]) for item in row["evidence_ids"]],
            result=row.get("tool_result", {}), attempts=attempts,
        ))
    return ReplayTape(case=case, actions=actions)


def main():
    parser = argparse.ArgumentParser(description="Build an exact-response tool replay tape from MAIA run records.")
    parser.add_argument("--entry", action="append", required=True, help="ACTION=path/to/state.json#R1-Q1")
    parser.add_argument("--mask", action="append", default=[], metavar="ACTION",
                        help="Return an explicit source outage for the selected action")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    tape = export_tape(args.entry)
    masked = set(args.mask)
    if masked - {action.id for action in tape.actions}:
        parser.error("--mask must name an action in the tape")
    for action in tape.actions:
        if action.id in masked:
            action.evidence = []
            action.result = {"status": "unavailable", "reason": "Source unavailable in this replay scenario."}
            action.attempts = []
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(tape.model_dump_json(indent=2) + "\n", encoding="utf-8")
    print(f"Sealed {len(tape.actions)} actions for {tape.case.ticker}: {args.output.resolve()}")


if __name__ == "__main__":
    main()
