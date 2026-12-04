"""Issue forward-only paper signals from MAIA's verified attribution."""

import argparse
import re
from bisect import bisect_right
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

from dotenv import load_dotenv
from pydantic import AwareDatetime, Field

from .attribution import AttributionAssessment, PairReview, decide_attribution
from .discovery import EASTERN
from .models import Case, DirectionDecision, FilingDirectionDecision, Investigation, Record
from .quant_data import StudySpec, sessions_between
from .quant_features import visible_evidence
from .quant_study import _time, checked_cases, read_json, write_json
from .reasoning import DeepSeekReasoner, ModelResponseError


HORIZON = 5


class Signal(Record):
    case_id: str
    ticker: str
    sector: str = Field(pattern=r"^[A-Z][A-Z0-9.-]{0,11}$")
    event_at: AwareDatetime
    cutoff_at: AwareDatetime
    investigation_at: AwareDatetime
    issued_at: AwareDatetime
    entry_at: AwareDatetime
    exit_at: AwareDatetime
    hypothesis_id: str | None
    decision: DirectionDecision


class SignalPair(Record):
    model: str = Field(min_length=1)
    maia: Signal
    filing: FilingDirectionDecision
    filing_source_ids: list[str] = Field(min_length=1)
    filing_issued_at: AwareDatetime


def window(cutoff):
    day = cutoff.astimezone(EASTERN).date()
    sessions = sessions_between(day, day, HORIZON)
    opens, closes = zip(*sessions)
    if cutoff not in closes:
        raise ValueError("Evidence cutoff must be the reaction session close")
    first = bisect_right(opens, cutoff)
    return opens[first], closes[first + HORIZON - 1]


def issue(state, sector, decide, clock=lambda: datetime.now(timezone.utc)):
    case = Case.model_validate(state["case"])
    if (case.synthetic or case.prices.stock_end >= case.prices.stock_start or case.cutoff_at != case.prices.end_at
            or sector == case.ticker or not re.fullmatch(r"[A-Z][A-Z0-9.-]{0,11}", sector)):
        raise ValueError("Expected a declining real event, reaction close, and a distinct sector ETF")
    entry, exit_ = window(case.cutoff_at)
    recorded = _time(state["recorded_at"]) if state.get("recorded_at") else None
    if recorded is None or not case.cutoff_at <= recorded <= clock() < entry:
        raise ValueError("Investigation must be recorded after reaction close and signal issued before the next open")
    hypothesis_id, decision = direction_from_investigation(case, state, sector, entry, exit_, decide)
    issued = clock()
    if not recorded <= issued < entry:
        raise ValueError("Signal missed the opening deadline")
    return Signal(case_id=case.case_id, ticker=case.ticker, sector=sector, event_at=case.event_at,
                  cutoff_at=case.cutoff_at, investigation_at=recorded, issued_at=issued, entry_at=entry, exit_at=exit_,
                  hypothesis_id=hypothesis_id, decision=decision)


def direction_from_investigation(case, state, sector, entry, exit_, decide):
    sources = visible_evidence(state["evidence"], case.cutoff_at)
    if len(sources) != len(state["evidence"]):
        raise ValueError("Investigation includes evidence outside of the declared cutoff")
    audit = state.get("attribution") or {}
    hypothesis, pairs = None, []
    if audit.get("semantic_review") and audit.get("proposed_assessment"):
        conclusion, checked = decide_attribution(case, list(sources.values()),
            Investigation.model_validate(state["investigation"]),
            AttributionAssessment.model_validate(audit["proposed_assessment"]),
            PairReview.model_validate(audit["semantic_review"]))
        if conclusion.status == "leading":
            hypothesis = next(row for row in checked["candidates"] if row["hypothesis_id"] == conclusion.hypothesis_id)
            pairs = hypothesis["matched_pairs"]
    if pairs:
        decision = DirectionDecision.model_validate(decide({"ticker": case.ticker, "sector": sector,
            "evidence_cutoff": case.cutoff_at.isoformat(), "entry_at": entry.isoformat(), "exit_at": exit_.isoformat(),
            "mechanism": hypothesis["mechanism"], "remaining_gap": hypothesis["key_gap"], "verified_pairs": pairs}))
        citations = set(decision.pair_ids)
        if not citations <= {pair["pair_id"] for pair in pairs} or (decision.side != "flat" and not citations):
            decision = DirectionDecision(side="flat", reason="Direction lacks valid paired citations.",
                                         invalidation="A valid, time-eligible pair is required.")
    else:
        decision = DirectionDecision(side="flat", reason="No leading cause with a verified evidence pair.",
                                     invalidation="Revisit if qualifying evidence is obtained before entry.")
    return hypothesis["hypothesis_id"] if hypothesis else None, decision


def issue_pair(state, sector, reasoner, clock=lambda: datetime.now(timezone.utc)):
    config = state.get("config", {})
    if (config.get("model") != reasoner.model or config.get("mode") != "deepseek"
            or config.get("input") not in {"company_and_date", "live_market"} or config.get("baseline")
            or not config.get("countercheck") or not config.get("tested_attribution") or not config.get("max_rounds")
            or not config.get("market_commentary")):
        raise ValueError("Paired signals require a full live investigation with the same DeepSeek model")
    case = Case.model_validate(state["case"])
    shared, originals = filing_packet(case, sector)

    def full(packet):
        return safe_full_direction(reasoner, {**shared, **packet})

    maia = issue(state, sector, full, clock)
    filing = filing_direction(reasoner, shared, originals)
    finished = clock()
    if not maia.issued_at <= finished < maia.entry_at:
        raise ValueError("Paired signal missed the opening deadline")
    return SignalPair(model=reasoner.model, maia=maia, filing=filing, filing_source_ids=list(originals),
                      filing_issued_at=finished)


def filing_packet(case, sector):
    originals = visible_evidence([e.model_dump(mode="json") for e in case.evidence
                                 if e.kind == "filing" and e.published_at == case.event_at], case.cutoff_at)
    if not originals:
        raise ValueError("Original issuer disclosure is unavailable")
    entry, exit_ = window(case.cutoff_at)
    shared = {"ticker": case.ticker, "sector": sector, "evidence_cutoff": case.cutoff_at.isoformat(),
              "entry_at": entry.isoformat(), "exit_at": exit_.isoformat(),
              "issuer_filing": [{"id": e.id, "text": e.text} for e in originals.values()]}

    return shared, originals


def safe_full_direction(reasoner, packet):
    try:
        return reasoner.assess_direction(packet)
    except ModelResponseError:
        return DirectionDecision(side="flat", reason="The full investigation returned an unverified direction.",
                                 invalidation="A verified directional thesis is required.")


def filing_direction(reasoner, shared, originals):
    try:
        filing = FilingDirectionDecision.model_validate(reasoner.assess_filing_direction(shared))
        ids = set(filing.evidence_ids)
        if not ids <= originals.keys() or (filing.side != "flat" and not ids):
            raise ModelResponseError("Filing direction lacks valid source IDs")
    except ModelResponseError:
        filing = FilingDirectionDecision(side="flat", reason="The single-pass model returned an unverified signal.",
                                         invalidation="A directional thesis must cite original filing evidence.")
    return filing


def score(collection, signals):
    spec = StudySpec.model_validate(collection["spec"])
    if spec.holding_sessions != HORIZON:
        raise ValueError("Directional signals require a five-session collection")
    cases = {case.case_id: (case, row) for case, row in checked_cases(collection, spec)}
    rows = []
    seen = set()
    cost = spec.round_trip_bps / 10_000
    for signal in signals:
        if signal.case_id in seen or signal.case_id not in cases:
            raise ValueError(f"Duplicate or unmatched signal {signal.case_id}")
        seen.add(signal.case_id)
        case, row = cases[signal.case_id]
        entry, exit_ = window(case.cutoff_at)
        if ((signal.ticker, signal.sector, signal.event_at, signal.cutoff_at) !=
                (case.ticker, case.prices.benchmark_ticker, case.event_at, case.cutoff_at)
                or (signal.entry_at, signal.exit_at) != (entry, exit_)
                or not case.cutoff_at <= signal.investigation_at <= signal.issued_at < entry):
            raise ValueError(f"Signal identity or chronology failed for {signal.case_id}")
        direction = {"long": 1, "short": -1, "flat": 0}[signal.decision.side]
        if direction and (not signal.hypothesis_id or not signal.decision.pair_ids):
            raise ValueError(f"Directional signal lacks attribution evidence: {signal.case_id}")
        outcome = row["outcome"]
        if outcome and (entry, exit_) != (_time(outcome["entry_at"]), _time(outcome["exit_at"])):
            raise ValueError("Collection applies a different execution window")
        spread = outcome["relative_return"] if outcome else None
        rows.append({**signal.model_dump(mode="json"), "net": (direction * spread - cost * bool(direction))
                     if spread is not None else None, "always_short_net": -spread - cost if spread is not None else None})
    scored = [r for r in rows if r["net"] is not None]
    trades = [r for r in scored if r["decision"]["side"] != "flat"]
    return {"eligible_events": len(cases), "archived_signals": len(rows), "scored_signals": len(scored),
            "directions": dict(Counter(r["decision"]["side"] for r in rows)),
            "mean_net_per_scored_event": mean(r["net"] for r in scored) if scored else None,
            "always_short_same_scored_events": mean(r["always_short_net"] for r in scored) if scored else None,
            "win_rate": mean(r["net"] > 0 for r in trades) if trades else None, "signals": rows}


def score_pairs(collection, pairs):
    if len({pair.model for pair in pairs}) > 1:
        raise ValueError("A paired study requires the same model for every event")
    full = score(collection, [pair.maia for pair in pairs])
    cost = StudySpec.model_validate(collection["spec"]).round_trip_bps / 10_000
    rows = []
    for pair, maia in zip(pairs, full["signals"]):
        if not pair.maia.issued_at <= pair.filing_issued_at < pair.maia.entry_at:
            raise ValueError(f"Filing branch missed the common deadline for {pair.maia.case_id}")
        citations = set(pair.filing.evidence_ids)
        if not citations <= set(pair.filing_source_ids) or (pair.filing.side != "flat" and not citations):
            raise ValueError(f"Filing signal cites unavailable sources for {pair.maia.case_id}")
        direction = {"long": 1, "short": -1, "flat": 0}[pair.filing.side]
        benchmark = maia["always_short_net"]
        filing_net = direction * (-benchmark - cost) - cost * bool(direction) if benchmark is not None else None
        rows.append({"pair": pair.model_dump(mode="json"), "maia_net": maia["net"], "filing_net": filing_net,
                     "maia_minus_filing": maia["net"] - filing_net if filing_net is not None else None})
    completed = [row for row in rows if row["maia_minus_filing"] is not None]
    per_arm = {}
    for arm, side in (("maia", lambda p: p["maia"]["decision"]["side"]), ("filing", lambda p: p["filing"]["side"])):
        values = [row[f"{arm}_net"] for row in completed]
        trades = [row[f"{arm}_net"] for row in completed if side(row["pair"]) != "flat"]
        per_arm[arm] = {"directions": dict(Counter(side(row["pair"]) for row in rows)), "scored_trades": len(trades),
                        "mean_net_per_scored_event": mean(values) if values else None,
                        "win_rate": mean(net > 0 for net in trades) if trades else None}
    return {"eligible_events": full["eligible_events"], "paired_signals": len(rows), "scored_pairs": len(completed),
            "arms": per_arm, "mean_maia_minus_filing": mean(row["maia_minus_filing"] for row in completed)
            if completed else None, "pairs": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("issue", "issue-pair"):
        command = commands.add_parser(name)
        command.add_argument("--state", type=Path, required=True)
        command.add_argument("--sector", required=True)
        command.add_argument("--output", type=Path, required=True)
    for name in ("score", "score-pairs"):
        command = commands.add_parser(name)
        command.add_argument("--collection", type=Path, required=True)
        command.add_argument("--signals", type=Path, required=True, help="Directory of original signal JSON files")
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.output.exists():
            raise FileExistsError(args.output)
        if args.command in {"issue", "issue-pair"}:
            load_dotenv()
            state = read_json(args.state)
            if args.command == "issue-pair":
                result = issue_pair(state, args.sector, DeepSeekReasoner()).model_dump(mode="json")
            else:
                result = issue(state, args.sector, lambda packet: DeepSeekReasoner().assess_direction(packet)).model_dump(mode="json")
        else:
            if not args.signals.is_dir():
                raise ValueError("Signal directory does not exist")
            paths = sorted(args.signals.glob("*.json"))
            collection = read_json(args.collection)
            if args.command == "score-pairs":
                pairs = [SignalPair.model_validate(read_json(path)) for path in paths]
                for path, pair in zip(paths, pairs):
                    if datetime.fromtimestamp(path.stat().st_mtime, timezone.utc) >= pair.maia.entry_at:
                        raise ValueError(f"Pair file must be saved before the entry open: {path.name}")
                result = score_pairs(collection, pairs)
            else:
                result = score(collection, [Signal.model_validate(read_json(p)) for p in paths])
        write_json(args.output, result)
        print(args.output.resolve(), flush=True)
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        parser.exit(1, f"Paper signal failed ({type(exc).__name__}): {str(exc)[:300]}\n")


if __name__ == "__main__":
    main()
