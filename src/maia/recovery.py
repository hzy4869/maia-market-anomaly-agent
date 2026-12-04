"""Compare one-call recovery policies from a frozen guidance-check failure."""

import argparse
import hashlib
import json
import os
import re
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter

from dotenv import load_dotenv
from pydantic import Field, TypeAdapter, model_validator

from .cli import wait_for_viewer
from .earnings import (GUIDANCE_METRICS, EarningsExtraction, EarningsFigure, compare_earnings,
                       issuer_guidance_candidates)
from .live import LiveRun, serve_dashboard, show_dashboard
from .models import Case, Evidence, Investigation, Record, SearchRequest
from .reasoning import APIReasoner, DeepSeekReasoner


ACTIONS = {
    "repair_issuer": "Re-extract the issuer guidance from the frozen SEC text, including the exact forward period and full range.",
    "check_archived_estimate": "Look for the requested metric in the frozen pre-release estimate sources.",
    "stop": "Record the remaining evidence gap without spending a tool call.",
}
COMPARISONS = {"guidance_above_estimate", "guidance_below_estimate", "estimate_inside_guidance"}


def digest(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def available(item, cutoff):
    return (item.published_at.utcoffset() is not None and item.published_at <= cutoff
            and (item.updated_at is None or (item.updated_at.utcoffset() is not None and item.updated_at <= cutoff)))


class RecoveryCheckpoint(Record):
    case: Case
    investigation: Investigation
    visible: list[Evidence]
    history: list[dict] = Field(min_length=1)
    source_model: str
    budget: int = Field(default=1, ge=1, le=1)

    @model_validator(mode="after")
    def check_failure(self):
        request = self.request
        if request.tool != "check_earnings_expectation" or request.metric not in GUIDANCE_METRICS:
            raise ValueError("Recovery requires a forward-guidance comparison")
        if not self.missing:
            raise ValueError("The selected call has no recorded missing guidance side")
        if not self.missing <= {"actual", "estimate"}:
            raise ValueError("Unexpected guidance evidence side")
        known = {e.id for e in self.visible}
        if len(known) != len(self.visible) or any(not available(e, self.case.cutoff_at) for e in self.visible):
            raise ValueError("Checkpoint evidence has conflicting IDs or falls outside the observation window")
        ids = [row["id"] for row in self.history]
        if len(ids) != len(set(ids)) or any(not set(row["evidence_ids"]) <= known for row in self.history):
            raise ValueError("Checkpoint history must reference unique calls and observed evidence")
        return self

    @property
    def failed(self):
        return self.history[-1]

    @property
    def request(self):
        return SearchRequest.model_validate({key: self.failed[key] for key in SearchRequest.model_fields
                                             if key in self.failed})

    @property
    def missing(self):
        return {side for row in self.failed.get("tool_result", {}).get("checks", [])
                if row.get("metric") == self.request.metric and row.get("status") == "missing_data"
                for side in row.get("missing", [])}


def freeze(state, call_id):
    """Reconstruct the observable prefix without including the final report or later calls."""
    history = {}
    observed_ids = dict.fromkeys(state["trace"][0].get("evidence_ids", []))
    investigation = Investigation()
    ledger = {item["id"]: item for item in state["evidence"]}
    for step in state["trace"]:
        if step["node"] == "verify_earnings":
            for row in step["output"].get("observations", []):
                observed_ids.update(dict.fromkeys(id_ for id_ in (row["evidence_id"], row["period_evidence_id"])
                                                 if id_ in ledger))
        if step["node"] in {"investigate", "countercheck"}:
            if "output" in step:
                investigation = Investigation.model_validate(step["output"])
            for row in step.get("assessed_searches", []):
                if row["id"] in history:
                    history[row["id"]] = row
        for row in step.get("search_results", []):
            history[row["id"]] = row
            observed_ids.update(dict.fromkeys(row["evidence_ids"]))
            if row["id"] == call_id:
                return RecoveryCheckpoint(case=state["case"], investigation=investigation,
                                          visible=[ledger[id_] for id_ in observed_ids],
                                          history=list(history.values()), source_model=state["config"]["model"])
    raise ValueError(f"No executed tool call {call_id} in the investigation trace")


def estimate_sources(checkpoint, archive):
    event = checkpoint.case.event_at
    by_id = {item.id: item for item in [*checkpoint.case.evidence, *checkpoint.visible]}
    for item in archive:
        if (item.kind not in {"news", "other"} or not available(item, event)
                or max(item.published_at, item.updated_at or item.published_at) >= event):
            raise ValueError(f"Archive evidence {item.id} must be an external pre-disclosure source")
        if by_id.get(item.id, item) != item:
            raise ValueError(f"Archive evidence conflicts with {item.id}")
        by_id[item.id] = item
    return list({item.id: item for item in [*checkpoint.visible, *archive]
                 if item.kind in {"news", "other"} and available(item, event)
                 and max(item.published_at, item.updated_at or item.published_at) < event}.values())


def diagnose(checkpoint, previews):
    rejected = checkpoint.failed["tool_result"].get("rejected", [])
    reasons = sorted({row["reason"] for row in rejected if row.get("side") == "actual"
                      and row.get("metric") == checkpoint.request.metric})
    return {"issuer": ("validation_rejected" if reasons else "missing") if "actual" in checkpoint.missing else "verified",
            "issuer_rejection_reasons": reasons,
            "estimate": ("archive_available" if previews else "no_archived_source")
            if "estimate" in checkpoint.missing else "verified"}


def guided_action(diagnosis):
    if diagnosis["issuer"] == "validation_rejected":
        return "repair_issuer"
    if diagnosis["estimate"] == "archive_available":
        return "check_archived_estimate"
    return "repair_issuer" if diagnosis["issuer"] == "missing" else "stop"


def execute_action(checkpoint, action, previews, reasoner):
    case, metric = checkpoint.case, checkpoint.request.metric
    issuer = [item for item in case.evidence if item.kind == "filing"
              and case.event_at <= item.published_at and available(item, case.cutoff_at)]
    observed = {item.id: item for item in checkpoint.visible}
    original = checkpoint.failed["tool_result"].get("observations", [])
    figures = [EarningsFigure.model_validate({key: row[key] for key in EarningsFigure.model_fields if key in row})
               for row in original]
    if action == "repair_issuer":
        # Target rejected passages first. Confirm the forecast period from the document, not the failed request.
        rejected_ids = {item["evidence_id"] for item in checkpoint.failed["tool_result"].get("rejected", [])
                        if item.get("side") == "actual" and item.get("metric") == metric}
        candidates = issuer_guidance_candidates([e for e in issuer if e.id in rejected_ids] or issuer, metric)
        observed.update({item.id: item for item in issuer})
        figures.extend(candidates if len(candidates) <= 20 - len(figures) else [])
    elif action == "check_archived_estimate" and previews:
        # The action consumes the archive on dispatch. Only its estimates may enter this branch.
        verified_periods = {row["period"] for row in original if row.get("side") == "actual"}
        period = next(iter(verified_periods)) if len(verified_periods) == 1 else None
        response = reasoner.extract_earnings(case, previews, metric=metric, fiscal_period=period)
        observed.update({item.id: item for item in previews})
        preview_ids = {item.id for item in previews}
        figures.extend([row for row in response.figures if row.side == "estimate"
                        and row.evidence_id in preview_ids][:20 - len(figures)])
    return compare_earnings(case, list(observed.values()), EarningsExtraction(figures=figures), metrics=(metric,))


def score(checkpoint, result, target_period):
    observations = [row for row in result["observations"] if row["period"] == target_period]
    actuals = {}
    for row in observations:
        if row["side"] == "actual":
            actuals.setdefault(row["basis"], set()).add((row["low"], row["high"]))
    values = {"actual": any(len(ranges) == 1 for ranges in actuals.values()),
              "estimate": any(row["side"] == "estimate" for row in observations)}
    justified = [row for row in result["checks"]
                 if row["status"] in COMPARISONS and row["estimate"]["period"] == target_period]
    return {"target_period": target_period, "new_verified_sides": sorted(side for side in checkpoint.missing if values.get(side)),
            "missing_sides": [side for side, verified in values.items() if not verified],
            "complete_comparison": bool(justified) and all(values.values())}


def choose(checkpoint, previews, reasoner):
    failure = {key: checkpoint.failed.get(key) for key in ("id", "query", "metric", "fiscal_period", "condition")}
    tool_result = checkpoint.failed["tool_result"]
    failure["tool_result"] = {key: tool_result.get(key) for key in ("checks", "observations", "rejected")}
    return reasoner.choose_recovery({
        "company": checkpoint.case.ticker, "event_at": checkpoint.case.event_at.isoformat(),
        "cutoff_at": checkpoint.case.cutoff_at.isoformat(), "budget": checkpoint.budget,
        "hypotheses": [h.model_dump(mode="json") for h in checkpoint.investigation.hypotheses],
        "search_history": [{key: row.get(key) for key in ("id", "tool", "query", "result", "assessment")}
                           for row in checkpoint.history],
        "observed_evidence": [{"id": e.id, "title": e.title} for e in checkpoint.visible],
        "failed_call": failure, "archived_preview_count": len(previews), "actions": ACTIONS,
    })


def compare(checkpoint, archive, reasoner, target_period, *, live=None):
    if not re.fullmatch(r"(?:Q[1-4]|FY) 20\d{2}", target_period):
        raise ValueError("Target period must use Qn YYYY or FY YYYY")
    previews = estimate_sources(checkpoint, archive)
    diagnosis = diagnose(checkpoint, previews)
    checkpoint_id = digest(checkpoint.model_dump(mode="json"))
    usage_before = len(reasoner.usage)
    started = perf_counter()
    with (live.step("freeze_recovery") if live else nullcontext({})) as step:
        nomination = choose(checkpoint, previews, reasoner)
        step.update(checkpoint=checkpoint_id, request_id=checkpoint.failed["id"], diagnosis=diagnosis,
                    nomination=nomination.model_dump(mode="json"))
    shared_time = perf_counter() - started
    shared_usage = reasoner.usage[usage_before:]
    branches = {}
    responses = {}
    for policy, action in (("model", nomination.action), ("harness", guided_action(diagnosis))):
        node = f"recovery_{policy}"
        with (live.step(node, from_node="freeze_recovery", action=action) if live else nullcontext({})) as step:
            reused = action in responses
            if not reused:
                usage_before = len(reasoner.usage)
                started = perf_counter()
                error_type = None
                try:
                    outcome = execute_action(checkpoint, action, previews, reasoner)
                except RuntimeError as exc:
                    error_type = type(exc).__name__
                    outcome = execute_action(checkpoint, "stop", previews, reasoner)
                responses[action] = (outcome, error_type, perf_counter() - started, reasoner.usage[usage_before:])
            outcome, error_type, duration, usage = responses[action]
            status = ("tool_error" if error_type else "stopped" if action == "stop" else
                      "archive_unavailable" if action == "check_archived_estimate" and not previews else "evaluated")
            branch = {"action": action, "action_status": status, "actions_used": int(action != "stop"),
                      "duration_seconds": duration, "model_usage": usage, "response_reused": reused,
                      **outcome, "error_type": error_type, "score": score(checkpoint, outcome, target_period)}
            # Forks never modify the frozen state or read from the other branch.
            if checkpoint_id != digest(checkpoint.model_dump(mode="json")):
                raise RuntimeError("Recovery branch modified its checkpoint")
            branches[policy] = branch
            step.update(action=action, status=status, actions_used=branch["actions_used"],
                        observations=branch["observations"], **branch["score"])
    return {"case_id": checkpoint.case.case_id, "checkpoint": checkpoint_id,
            "failed_request": checkpoint.failed["id"], "metric": checkpoint.request.metric,
            "case_cutoff": checkpoint.case.cutoff_at.isoformat(), "prefix_calls": len(checkpoint.history),
            "budget_per_branch": checkpoint.budget, "source_model": checkpoint.source_model, "model": reasoner.model,
            "archive_digest": digest([e.model_dump(mode="json") for e in previews]),
            "diagnosis": diagnosis, "nomination": nomination.model_dump(mode="json"),
            "shared_duration_seconds": shared_time, "shared_model_usage": shared_usage, "branches": branches}


def write_json(path, contents):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as output:
        output.write(json.dumps(contents, ensure_ascii=False, indent=2) + "\n")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    seal = sub.add_parser("freeze", help="Seal one failed guidance call and its observed history")
    seal.add_argument("--state", type=Path, required=True)
    seal.add_argument("--request", required=True, help="Executed call ID such as R2-Q3")
    seal.add_argument("--output", type=Path, required=True)
    trial = sub.add_parser("compare", help="Continue two branches from the same sealed failure")
    trial.add_argument("--checkpoint", type=Path, required=True)
    trial.add_argument("--archive", type=Path, help="Optional JSON list of historical pre-disclosure Evidence records")
    trial.add_argument("--target-period", required=True, help="Predeclared evaluation period, e.g. 'Q1 2026'")
    trial.add_argument("--mode", choices=("deepseek", "api"), default="deepseek")
    trial.add_argument("--live", action="store_true")
    trial.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "freeze":
            checkpoint = freeze(read_json(args.state), args.request)
            payload = checkpoint.model_dump(mode="json")
            write_json(args.output, {"version": 1, "digest": digest(payload), "checkpoint": payload})
        else:
            artifact = read_json(args.checkpoint)
            if artifact["version"] != 1 or artifact["digest"] != digest(artifact["checkpoint"]):
                raise ValueError("Checkpoint version or digest mismatch")
            checkpoint = RecoveryCheckpoint.model_validate(artifact["checkpoint"])
            archive = TypeAdapter(list[Evidence]).validate_python(read_json(args.archive)) if args.archive else []
            load_dotenv()
            reasoner = (DeepSeekReasoner if args.mode == "deepseek" else APIReasoner)()
            if args.live:
                run_live(checkpoint, archive, reasoner, args)
            else:
                write_json(args.output, compare(checkpoint, archive, reasoner, args.target_period))
        print(args.output.resolve(), flush=True)
    except (ValueError, RuntimeError, OSError) as exc:
        parser.exit(1, f"Recovery failed ({type(exc).__name__}): {str(exc)[:400]}\n")


def run_live(checkpoint, archive, reasoner, args):
    live = LiveRun("freeze_recovery", secrets=(os.getenv(key, "").strip()
                                              for key in ("DEEPSEEK_API_KEY", "MAIA_API_KEY")))
    live.set_topology(["freeze_recovery", "recovery_model", "recovery_harness", "write_report"], [
        ("freeze_recovery", "recovery_model"), ("freeze_recovery", "recovery_harness"),
        ("recovery_model", "write_report"), ("recovery_harness", "write_report"),
    ])
    with serve_dashboard(live) as url:
        live.emit("run_started", details={"company": checkpoint.case.ticker})
        show_dashboard(url)
        try:
            result = compare(checkpoint, archive, reasoner, args.target_period, live=live)
            with live.step("write_report") as step:
                write_json(args.output, result)
                step.update(report_path=str(args.output.resolve()))
        except Exception as exc:
            live.emit("run_failed", details={"error_type": type(exc).__name__})
            wait_for_viewer(live)
            raise
        live.emit("run_finished", details={"report_path": str(args.output.resolve())})
        wait_for_viewer(live)


if __name__ == "__main__":
    main()
