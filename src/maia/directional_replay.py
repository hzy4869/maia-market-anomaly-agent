"""Replay dated financial evidence without giving the investigator realized returns."""

import argparse
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, time, timezone
from pathlib import Path
from statistics import mean
from threading import Lock
from time import monotonic, sleep

import httpx
from dotenv import load_dotenv

from .commentary import MarketCommentarySearch
from .discovery import EASTERN
from .graph import build_graph
from .models import Case, DirectionDecision, FilingDirectionDecision, Investigation, SearchRequest
from .providers import LocalEvidenceStore
from .quant_data import StudySpec
from .quant_features import archive_index, case_key, visible_evidence
from .quant_study import _time, checked_cases, read_json, write_json
from .reasoning import DeepSeekReasoner, ModelBalanceError, ModelRateLimitError, ModelResponseError
from .trade_signal import (HORIZON, direction_from_investigation, filing_direction, filing_packet,
                           safe_full_direction, window)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


class ReplayReasoner(DeepSeekReasoner):
    _pace_lock = Lock()
    _next_request = 0.
    billing_error = None

    def _request_json(self, *args, **kwargs):
        for pause in (4, 8, 16, 25, 40, 0):
            with self._pace_lock:
                planned = max(monotonic(), ReplayReasoner._next_request)
                ReplayReasoner._next_request = planned + .65
            sleep(max(0., planned - monotonic()))
            try:
                return super()._request_json(*args, **kwargs)
            except ModelBalanceError as exc:
                self.billing_error = exc
                raise
            except ModelRateLimitError:
                if not pause:
                    raise
                with self._pace_lock:
                    ReplayReasoner._next_request = max(ReplayReasoner._next_request, monotonic() + pause)


def cohort(collection, spec, limit=None):
    boundary = datetime.combine(spec.holdout_from, time.min, EASTERN)
    rows = [(case, row) for case, row in checked_cases(collection, spec) if _time(row["signal_at"]) >= boundary]
    if limit is not None:
        if not 0 < limit <= len(rows):
            raise ValueError(f"Requested {limit} events, but only {len(rows)} meet the screening rules")
        rows = sorted(rows, key=lambda item: (item[0].event_at, item[0].case_id), reverse=True)[:limit]
    return rows


def prepare(collection, archive, limit=None, *, client=None, search_key="", workers=4):
    spec = StudySpec.model_validate(collection["spec"])
    if spec.holding_sessions != HORIZON:
        raise ValueError("Directional replay needs a five-session collection")
    cases = [case for case, _ in cohort(collection, spec, limit)]
    indexed = archive_index(archive, cases)

    def freeze_case(case):
        official = [e.model_dump(mode="json") for e in case.evidence if e.kind == "filing"
                    and e.published_at == case.event_at]
        sources = visible_evidence(official, case.cutoff_at)
        # Reuse publisher excerpts only. Archived hypotheses, outcomes and tool conclusions are never loaded.
        for _, state, _ in indexed.get(case_key(case), []):
            eligible = visible_evidence([e for e in state.get("evidence", []) if e["kind"] in {"news", "transcript"}],
                                        case.cutoff_at)
            for item in eligible.values():
                sources.setdefault(item.id, item)
        attempts = []
        if client is not None:
            search = MarketCommentarySearch(client, search_key)
            found, attempts = search.search(case, SearchRequest(tool="market_commentary",
                query="earnings stock reaction revenue guidance profit margins",
                reason="Collect uniformly queried contemporaneous reporting"))
            rows = [item.model_dump(mode="json") for item in found if item.kind == "news"]
            for item in visible_evidence(rows, case.cutoff_at).values():
                sources.setdefault(item.id, item)
        frozen = case.model_copy(update={"evidence": list(sources.values())})
        return frozen.model_dump(mode="json"), attempts

    if client is not None:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            snapshots = list(pool.map(freeze_case, cases))
    else:
        snapshots = [freeze_case(case) for case in cases]
    tape = {"version": 1, "mode": "retrospective_as_of", "spec": spec.model_dump(mode="json"),
            "cases": [case for case, _ in snapshots]}
    if limit is not None:
        tape["cohort_limit"] = limit
    if client is not None:
        tape["commentary_capture"] = {case["case_id"]: attempts for case, attempts in snapshots}
    return tape


class FrozenCommentary:
    def search(self, case, request):
        before = request.time_window == "pre_event_expectations"
        sources = [e for e in case.evidence if e.kind == "news" and (
            max(e.published_at, e.updated_at or e.published_at) < case.event_at if before else
            case.event_at <= e.published_at and max(e.published_at, e.updated_at or e.published_at) <= case.cutoff_at
        )]
        found = LocalEvidenceStore().search(case.model_copy(update={"evidence": sources}), request.query)
        return found, [{"channel": "frozen_publishers", "time_window": request.time_window,
                        "status": "accepted" if found else "no_eligible_results",
                        "evidence_ids": [e.id for e in found]}]


def run_case(case, reasoner, *, market_tool=False):
    sector = case.prices.benchmark_ticker
    shared, originals = filing_packet(case, sector)
    control = filing_direction(reasoner, shared, originals)
    reasoner.allow_search = True
    reasoner.allow_market_commentary = market_tool
    graph = build_graph(reasoner, LocalEvidenceStore(), max_rounds=1, countercheck=True, tested_attribution=True,
                        commentary=FrozenCommentary() if market_tool else None)
    try:
        result = graph.invoke({"case": case, "investigation": Investigation()}, config={"recursion_limit": 25})
    except ModelResponseError:
        result = {}
        status = "model_error"
        identifier = None
        treatment = DirectionDecision(side="flat", reason="The investigation did not return a valid structured result.",
                                      invalidation="A valid investigation is required for a directional signal.")
    else:
        status = result["conclusion"].status
        state = {"evidence": [e.model_dump(mode="json") for e in result["evidence"]],
                 "investigation": result["investigation"].model_dump(mode="json"), "attribution": result.get("attribution")}
        identifier, treatment = direction_from_investigation(case, state, sector, *window(case.cutoff_at),
            lambda packet: safe_full_direction(reasoner, {**shared, **packet}))
    if error := getattr(reasoner, "billing_error", None):
        raise error
    return {"case_id": case.case_id, "model": reasoner.model, "run_at": datetime.now(timezone.utc).isoformat(),
            "filing": control.model_dump(mode="json"), "maia": treatment.model_dump(mode="json"),
            "maia_hypothesis_id": identifier, "attribution_status": status,
            "new_evidence": result.get("new_evidence_ids", []), "search_count": len(result.get("search_results", [])),
            "historical_external_sources": sum(e.kind in {"news", "transcript"} for e in case.evidence),
            "audit": result.get("attribution"), "model_usage": reasoner.usage}


def _run_jobs(items, execute, workers):
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(execute, item) for item in items]
        try:
            for job in as_completed(jobs):
                print(*job.result(), flush=True)
        except ModelBalanceError as exc:
            for job in jobs:
                job.cancel()
            raise SystemExit(f"Replay paused. {exc} Completed receipts remain on disk.") from None


def run(tape, output, workers, reasoner_factory=ReplayReasoner):
    if tape["version"] != 1 or tape["mode"] != "retrospective_as_of":
        raise ValueError("Expected an as-of replay tape")
    stamp = digest(tape)
    cases = [Case.model_validate(raw) for raw in tape["cases"]]
    output.mkdir(parents=True, exist_ok=True)
    expected_model = reasoner_factory().model

    def one(case):
        if len(visible_evidence([e.model_dump(mode="json") for e in case.evidence], case.cutoff_at)) != len(case.evidence):
            raise ValueError(f"Late evidence in frozen input for {case.case_id}")
        path = output / f"{case.case_id}.json"
        if path.exists():
            saved = read_json(path)
            if saved["tape_digest"] != stamp or saved["model"] != expected_model:
                raise ValueError(f"Incompatible checkpoint {path.name}")
            return case.case_id, saved["maia"]["side"], saved["filing"]["side"]
        result = run_case(case, reasoner_factory(), market_tool="commentary_capture" in tape)
        write_json(path, {**result, "tape_digest": stamp})
        return case.case_id, result["maia"]["side"], result["filing"]["side"]

    _run_jobs(cases, one, workers)


def context_decision(case, receipt, reasoner):
    existing = receipt["maia"]
    if existing["side"] != "flat":
        return existing
    sources = {e.id: e for e in case.evidence}
    candidates = []
    citation_ids = set()
    for row in (receipt.get("audit") or {}).get("candidates", []):
        passages = []
        for span in [*row["issuer_facts"], *row["market_reactions"], *row["conflicting_observations"]]:
            item = sources.get(span["evidence_id"])
            quote = " ".join(span["quote"].split())
            if item and quote and quote in " ".join(item.text.split()):
                passages.append({"id": item.id, "kind": item.kind, "quote": quote})
                citation_ids.add(item.id)
        if passages:
            candidates.append({"proposed_cause": row["mechanism"], "remaining_gap": row["key_gap"],
                               "conflicts": bool(row["conflicting_observations"]), "audited_passages": passages})
    if candidates:
        shared, _ = filing_packet(case, case.prices.benchmark_ticker)
        try:
            decision = FilingDirectionDecision.model_validate(reasoner.assess_context_direction({
                **shared, "attribution_status": receipt["attribution_status"],
                "hypotheses": candidates,
            }))
            if set(decision.evidence_ids) <= citation_ids and (decision.side == "flat" or decision.evidence_ids):
                return decision.model_dump(mode="json")
        except ModelResponseError:
            pass
    return existing


def run_context(tape, receipts, output, workers):
    stamp = digest(tape)
    output.mkdir(parents=True, exist_ok=True)

    def one(raw):
        case = Case.model_validate(raw)
        path = output / f"{case.case_id}.json"
        base = read_json(receipts / path.name)
        reasoner = ReplayReasoner()
        if base["tape_digest"] != stamp or base["model"] != reasoner.model:
            raise ValueError(f"Context source does not match the tape or model for {case.case_id}")
        base_hash = digest(base)
        if path.exists():
            saved = read_json(path)
            if saved["source_digest"] != base_hash:
                raise ValueError(f"Context rerun does not match {path.name}")
            return case.case_id, saved["maia_context"]["side"]
        decision = context_decision(case, base, reasoner)
        write_json(path, {**base, "source_digest": base_hash, "maia_context": decision})
        return case.case_id, decision["side"]

    _run_jobs(tape["cases"], one, workers)


def score(tape, collection, receipts):
    spec = StudySpec.model_validate(tape["spec"])
    if spec != StudySpec.model_validate(collection["spec"]) or tape["mode"] != "retrospective_as_of":
        raise ValueError("Collection and replay protocol do not match")
    labels = {case.case_id: (case, row["outcome"]) for case, row in cohort(collection, spec, tape.get("cohort_limit"))}
    results = {row["case_id"]: row for row in receipts}
    ids = {row["case_id"] for row in tape["cases"]}
    if not ids:
        raise ValueError("The replay has no holdout events")
    if ids != results.keys() or ids != labels.keys() or len(receipts) != len(ids):
        raise ValueError("Every holdout event must have one frozen prediction before scoring")
    if len({row["model"] for row in receipts}) != 1:
        raise ValueError("Paired replay requires one common model")
    stamp = digest(tape)
    cost = spec.round_trip_bps / 10_000
    with_context = ["maia_context" in receipt for receipt in receipts]
    if any(with_context) and not all(with_context):
        raise ValueError("Context decisions must cover the same frozen cohort")
    trades = []
    for raw in tape["cases"]:
        case = Case.model_validate(raw)
        original, outcome = labels[case.case_id]
        row = results[case.case_id]
        if row["tape_digest"] != stamp or case.model_dump(exclude={"evidence"}) != original.model_dump(exclude={"evidence"}):
            raise ValueError(f"Receipt or execution window does not match {case.case_id}")
        if outcome is None:
            continue
        if tuple(map(_time, (outcome["entry_at"], outcome["exit_at"]))) != window(case.cutoff_at):
            raise ValueError("Collection and replay use different execution sessions")
        spread = outcome["relative_return"]
        decisions = {"maia": DirectionDecision.model_validate(row["maia"]).side,
                     "filing": FilingDirectionDecision.model_validate(row["filing"]).side, "all_short": "short"}
        if all(with_context):
            base = {key: value for key, value in row.items() if key not in {"maia_context", "source_digest"}}
            if row["source_digest"] != digest(base):
                raise ValueError(f"Context quote audit does not match {case.case_id}")
            decision = row["maia_context"]
            schema = FilingDirectionDecision if "evidence_ids" in decision else DirectionDecision
            decisions["maia_context"] = schema.model_validate(decision).side
        net = {arm: 0. if side == "flat" else (spread if side == "long" else -spread) - cost
               for arm, side in decisions.items()}
        trades.append({"case_id": case.case_id, "ticker": case.ticker, "sides": decisions, "net": net,
                       "outcome": outcome, "historical_external_sources": row["historical_external_sources"],
                       "search_count": row["search_count"], "attribution_status": row["attribution_status"]})
    arms = {}
    for arm in ("filing", "maia", "all_short", *(["maia_context"] if all(with_context) else [])):
        taken = [row["net"][arm] for row in trades if row["sides"][arm] != "flat"]
        arms[arm] = {"trades": len(taken), "wins": sum(value > 0 for value in taken),
                     "net_per_event": mean(row["net"][arm] for row in trades) if trades else None}
    return {"mode": tape["mode"], "tape_digest": stamp, "model": receipts[0]["model"],
            "predictions": len(receipts), "scored_pairs": len(trades), "cost_bps": spec.round_trip_bps,
            "events_with_external_sources": sum(row["historical_external_sources"] > 0 for row in receipts),
            "attribution_leads": sum(row["attribution_status"] == "leading" for row in receipts),
            "direction_disagreements": sum(row["sides"]["maia"] != row["sides"]["filing"] for row in trades),
            "maia_minus_filing_per_event": mean(row["net"]["maia"] - row["net"]["filing"] for row in trades)
            if trades else None, "arms": arms, "trades": trades}


def render_report(result):
    model = result["model"]
    lines = ["# MAIA 多空历史回放", "", f"{model} · {result['scored_pairs']} 起事件 · 每笔往返成本 {result['cost_bps']:g} bps",
             "", "只用反应日收盘前可见的快照重建判断。两组信号封存后，才合并下一次开盘至第五日收盘的结果。",
             "", "| 策略 | 触发交易 | 盈利 | 每事件净收益 |", "| --- | ---: | ---: | ---: |"]
    for arm, title in (("filing", "仅财报"), ("maia", "MAIA 严格归因"),
                       ("maia_context", "MAIA 条件判断"), ("all_short", "全部相对做空")):
        if arm not in result["arms"]:
            continue
        row = result["arms"][arm]
        net = f"{row['net_per_event']:+.2%}" if row["net_per_event"] is not None else "—"
        lines.append(f"| {title} | {row['trades']} | {row['wins']} | {net} |")
    lines.extend(["", f"有外部快照的事件 {result['events_with_external_sources']} 起，"
                  f"核验到主导跌因 {result['attribution_leads']} 起，方向分歧 {result['direction_disagreements']} 起。",
                  "", "观望的事件收益为零。历史材料经过时间筛选，模型为现时版本，档案覆盖不均衡。"
                  "收益属于事后重建的研究结果。", "", "## 逐事件结果", "",
                  "| 股票 | 入场 | 财报方向 | 严格方向 | 条件方向 | 财报净收益 | 严格净收益 | 条件净收益 |",
                  "| --- | --- | --- | --- | --- | ---: | ---: | ---: |"])
    for row in result["trades"]:
        side, net = row["sides"], row["net"]
        context_net = f"{net['maia_context']:+.2%}" if "maia_context" in net else "—"
        lines.append(f"| {row['ticker']} | {row['outcome']['entry_at'][:10]} | {side['filing']} | {side['maia']} | "
                     f"{side.get('maia_context', '—')} | {net['filing']:+.2%} | {net['maia']:+.2%} | {context_net} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    freeze = commands.add_parser("prepare")
    predict = commands.add_parser("run")
    context = commands.add_parser("context")
    evaluate = commands.add_parser("score")
    for command in (freeze, evaluate):
        command.add_argument("--collection", type=Path, required=True)
    for command in (predict, context, evaluate):
        command.add_argument("--tape", type=Path, required=True)
        command.add_argument("--receipts", type=Path, required=True)
    for command in (freeze, evaluate):
        command.add_argument("--output", type=Path, required=True)
    freeze.add_argument("--archive-runs", type=Path, required=True)
    freeze.add_argument("--limit", type=int, help="Keep the latest N eligible events by filing timestamp")
    freeze.add_argument("--collect-commentary", action="store_true", help="Freeze dated publisher results for every event")
    freeze.add_argument("--workers", type=int, choices=range(1, 13), default=6)
    predict.add_argument("--workers", type=int, choices=range(1, 13), default=4)
    context.add_argument("--workers", type=int, choices=range(1, 13), default=4)
    context.add_argument("--output", type=Path, required=True)
    evaluate.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        if args.output.exists():
            raise FileExistsError(args.output)
        collection = read_json(args.collection)
        if args.collect_commentary:
            load_dotenv()
            key = os.getenv("DEEPSEEK_API_KEY", "").strip()
            if not key:
                raise ValueError("Set DEEPSEEK_API_KEY for commentary capture")
            with httpx.Client(timeout=12, follow_redirects=False) as client:
                tape = prepare(collection, args.archive_runs, args.limit, client=client, search_key=key,
                               workers=args.workers)
        else:
            tape = prepare(collection, args.archive_runs, args.limit)
        write_json(args.output, tape)
    elif args.command == "run":
        load_dotenv()
        run(read_json(args.tape), args.receipts, args.workers)
    elif args.command == "context":
        load_dotenv()
        run_context(read_json(args.tape), args.receipts, args.output, args.workers)
    else:
        receipts = [read_json(file) for file in sorted(args.receipts.glob("*.json"))]
        result = score(read_json(args.tape), read_json(args.collection), receipts)
        write_json(args.output, result)
        if args.report:
            with args.report.open("x", encoding="utf-8") as output:
                output.write(render_report(result))


if __name__ == "__main__":
    main()
