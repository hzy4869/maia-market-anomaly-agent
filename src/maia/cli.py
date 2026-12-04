import argparse
import json
import os
from contextlib import nullcontext
from datetime import date, datetime, timezone
from pathlib import Path

import httpx
from dotenv import load_dotenv

from .commentary import MarketCommentarySearch
from .discovery import discover_case
from .graph import build_graph
from .investigation_tools import InvestigationTools
from .live import LiveRun, serve_dashboard, show_dashboard
from .market import EarningsEvent, build_market_case
from .models import Case, Investigation
from .providers import LocalEvidenceStore
from .reasoning import APIReasoner, DeepSeekReasoner
from .report import render_discovery, render_report, render_steps
from .replay import ReplayTape
from .routing_calibration import RoutingPrior


def save_run(root, run_id, state, report):
    recorded_at = datetime.now(timezone.utc)
    timestamp = recorded_at.strftime("%Y%m%dT%H%M%S%fZ")
    output = root / f"{run_id}_{timestamp}"
    output.mkdir(parents=True, exist_ok=False)
    state = {**state, "recorded_at": recorded_at.isoformat()}
    (output / "state.json").write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    (output / "report.md").write_text(report, encoding="utf-8")
    report_path = (output / "report.md").resolve()
    print(f"Report: {report_path}")
    return report_path


def main():
    parser = argparse.ArgumentParser(description="MAIA evidence-led investigation")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("case", type=Path, nargs="?", help="Prepared case JSON file")
    source.add_argument("--event", type=Path, help="Load US daily closes and a filing from an event JSON")
    source.add_argument("--company", help="Find a nearby disclosure for a US ticker or company name")
    source.add_argument("--replay-tools", type=Path, help="Use a sealed set of historical tool responses")
    parser.add_argument("--date", type=date.fromisoformat, help="Target date (YYYY-MM-DD) for --company")
    reasoners = {"deepseek": DeepSeekReasoner, "api": APIReasoner}
    parser.add_argument("--mode", choices=reasoners, default="deepseek",
                        help="Inference backend (default: deepseek)")
    parser.add_argument("--max-rounds", type=int, default=2)
    parser.add_argument("--no-countercheck", action="store_true", help="Ablation: skip critique node")
    parser.add_argument("--replay-first-action", metavar="ACTION",
                        help="Spend the first replay call on the same known action for a controlled intervention")
    parser.add_argument("--market-commentary", action=argparse.BooleanOptionalAction, default=None,
                        help="Search publisher channels during follow-up (default for DeepSeek company/date runs)")
    parser.add_argument("--earnings-check", action="store_true",
                        help="Verify quarterly revenue and EPS against dated pre-release estimates")
    parser.add_argument("--tool-policy", choices=("dynamic", "fixed", "quant-first", "contrastive", "gap-aware",
                                                 "calibrated"),
                        help="Run one tool per round. Quant-first measures abnormal returns before adaptive follow-up")
    parser.add_argument("--reliability-profile", type=Path, help="Tool outcome frequencies for calibrated replay")
    parser.add_argument("--baseline", action="store_true",
                        help="Run one model call with all eligible case evidence")
    parser.add_argument("--legacy-conclusion", action="store_true",
                        help="Use the earlier free-form conclusion for comparison experiments")
    context = parser.add_mutually_exclusive_group()
    context.add_argument("--full-context", action="store_true",
                         help="Send the entire filing to discovery in a single call")
    context.add_argument("--compact-context", action="store_true",
                         help="Experimental extractive context for planning and revision")
    parser.add_argument("--live", action="store_true", help="Open a local browser dashboard for live debugging")
    parser.add_argument("--output", type=Path, default=Path("runs"))
    args = parser.parse_args()
    if (args.company is None) != (args.date is None):
        parser.error("--company and --date must be used together")
    if args.market_commentary is None:
        args.market_commentary = bool(args.company and args.mode == "deepseek" and
                                      not args.baseline and args.max_rounds > 0)
    if args.market_commentary and (args.baseline or args.max_rounds == 0):
        parser.error("--market-commentary requires follow-up rounds")
    if args.earnings_check and args.baseline:
        parser.error("--earnings-check adds extraction to the investigation and is incompatible with --baseline")
    if args.baseline and args.compact_context:
        parser.error("--baseline passes the complete collected evidence to the model")
    if args.tool_policy and (args.baseline or args.earnings_check or args.max_rounds == 0):
        parser.error("--tool-policy needs follow-up rounds and cannot be combined with --baseline or --earnings-check")
    if args.replay_tools and (args.tool_policy not in {"dynamic", "contrastive", "gap-aware", "calibrated"}
                              or args.market_commentary or args.earnings_check):
        parser.error("--replay-tools uses sealed responses and supports dynamic, contrastive, gap-aware and calibrated")
    if args.tool_policy in {"gap-aware", "calibrated"} and not args.replay_tools:
        parser.error("Budgeted experimental policies require --replay-tools")
    if (args.reliability_profile is not None) != (args.tool_policy == "calibrated"):
        parser.error("--reliability-profile is required and only supported for calibrated replay")
    if args.replay_first_action is not None and not args.replay_tools:
        parser.error("--replay-first-action requires --replay-tools")
    load_dotenv()
    try:
        if args.live:
            run_live(args, reasoners[args.mode])
        else:
            run(args, reasoners[args.mode])
    except KeyboardInterrupt:
        parser.exit(130, "Investigation interrupted.\n")
    except Exception as exc:
        # Never dump API client configuration or environment variables.
        parser.exit(1, f"Investigation failed ({type(exc).__name__}): {str(exc)[:500]}\n")


def run_live(args, reasoner_type):
    first_node = "discover_case" if args.company is not None else "load_case"
    live = LiveRun(first_node, secrets=(os.getenv(key, "").strip()
                                      for key in ("DEEPSEEK_API_KEY", "MAIA_API_KEY", "FMP_API_KEY")))
    with serve_dashboard(live) as url:
        live.emit("run_started", details={"company": args.company, "target_date": args.date.isoformat() if args.date else None,
                                          "max_rounds": 0 if args.baseline else args.max_rounds,
                                          "tool_policy": args.tool_policy})
        show_dashboard(url)
        try:
            outcome = run(args, reasoner_type, live)
        except KeyboardInterrupt:
            live.emit("run_failed", details={"error_type": "KeyboardInterrupt"})
            raise
        except Exception as exc:
            live.emit("run_failed", details={"error_type": type(exc).__name__})
            print(f"Investigation failed ({type(exc).__name__}).", flush=True)
            wait_for_viewer(live)
            raise
        else:
            live.emit("run_finished", details=outcome)
            wait_for_viewer(live)


def wait_for_viewer(live):
    print("Close the live viewer from its page or press Ctrl+C here to exit.", flush=True)
    try:
        live.closed.wait()
    except KeyboardInterrupt:
        pass  # The investigation already reached a terminal state.


def run(args, reasoner_type, live=None):
    reasoner = reasoner_type()
    reasoner.compact_context = args.compact_context
    reasoner.progressive_discovery = not (args.full_context or args.baseline)
    routing_prior = RoutingPrior.model_validate_json(
        args.reliability_profile.read_text(encoding="utf-8-sig")
    ) if args.reliability_profile else None
    needs_search = args.market_commentary or args.earnings_check
    search_key = os.getenv("DEEPSEEK_API_KEY", "").strip() if needs_search or args.tool_policy else ""
    if needs_search and not search_key:
        raise ValueError("Set DEEPSEEK_API_KEY to enable publisher searches")
    discovery = None
    replay = None
    first_node = "discover_case" if args.company is not None else "load_case"
    with (live.step(first_node) if live else nullcontext({})) as step:
        if args.replay_tools:
            replay = ReplayTape.model_validate_json(args.replay_tools.read_text(encoding="utf-8-sig"))
            case = replay.case
        elif args.company is not None:
            def on_progress(label, **details):
                live.emit("discovery_progress", first_node, label=label, details=details)

            with httpx.Client(timeout=20, follow_redirects=False) as client:
                case, discovery = discover_case(client, args.company, args.date, reasoner.assess_disclosure,
                                                on_progress=on_progress if live else None)
            step.update(ticker=discovery["ticker"], filing_count=discovery["filing_count"],
                        candidates_checked=len(discovery["candidates"]))
        elif args.event:
            event = EarningsEvent.model_validate_json(args.event.read_text(encoding="utf-8-sig"))
            with httpx.Client(timeout=20, follow_redirects=False) as client:
                case = build_market_case(event, client)
        else:
            case = Case.model_validate_json(args.case.read_text(encoding="utf-8-sig"))
        if case is not None:
            step.update(case_id=case.case_id, ticker=case.ticker, event_at=case.event_at.isoformat())
        else:
            step.update(status="no_matching_event")
    if case is None:
        with (live.step("write_report") if live else nullcontext({})) as step:
            report_path = save_run(args.output, f"discovery_{args.date.isoformat()}", {
                "case": None, "discovery": discovery, "model_usage": reasoner.usage,
                "config": {"mode": args.mode, "model": reasoner.model, "input": "company_and_date",
                           "compact_context": reasoner.compact_context,
                           "progressive_discovery": reasoner.progressive_discovery},
            }, f"# MAIA Discovery: {discovery['ticker']}\n\n"
               f"{render_steps(discovery=discovery)}\n\n{render_discovery(discovery)}")
            step.update(report_path=str(report_path))
        return {"status": "no_matching_event", "report_path": str(report_path)}
    max_rounds = 0 if args.baseline else args.max_rounds
    countercheck = not (args.baseline or args.no_countercheck)
    reasoner.allow_search = max_rounds > 0 and args.tool_policy != "fixed"
    reasoner.allow_market_commentary = args.market_commentary
    reasoner.quant_first = args.tool_policy == "quant-first"
    reasoner.require_contrast = args.tool_policy == "contrastive"
    if replay is not None:
        reasoner.replay_menu = replay.menu()
        reasoner.reserved_replay_action = args.replay_first_action
    with httpx.Client(timeout=12, follow_redirects=False) as client:
        commentary = MarketCommentarySearch(client, search_key) if args.market_commentary else None
        previews = MarketCommentarySearch(client, search_key) if args.earnings_check else None
        fmp_key = os.getenv("FMP_API_KEY", "").strip()
        tools = InvestigationTools(client, reasoner, search_key, fmp_key) if (
            replay is None and (args.tool_policy or commentary is not None or fmp_key)
        ) else None
        reasoner.allow_earnings_call = tools is not None and "search_earnings_call" in tools.catalog(case)
        if args.tool_policy in {"dynamic", "quant-first", "contrastive"} and replay is None:
            reasoner.tool_catalog = {
                "local_search": "Search already collected documents for the case.", **tools.catalog(case)
            }
            if commentary is not None:
                reasoner.tool_catalog["market_commentary"] = (
                    "Search dated reports and analyst comments. Set time_window to reaction or pre_event_expectations."
                )
        graph = build_graph(reasoner, LocalEvidenceStore(all_initial=args.baseline),
                            max_rounds, countercheck, synthesize=not args.baseline, commentary=commentary,
                            earnings_check=args.earnings_check, earnings_previews=previews,
                            tools=tools, tool_policy=args.tool_policy, replay=replay,
                            replay_first_action=args.replay_first_action, routing_prior=routing_prior,
                            tested_attribution=not args.legacy_conclusion)
        inputs = {"case": case, "investigation": Investigation()}
        config = {"recursion_limit": 40}
        result = live.invoke(graph, inputs, config) if live else graph.invoke(inputs, config=config)
    state = {
        "case": case.model_dump(mode="json"),
        "evidence": [e.model_dump(mode="json") for e in result["evidence"]],
        "investigation": result["investigation"].model_dump(mode="json"),
        "conclusion": result["conclusion"].model_dump(mode="json"),
        "hypothesis_origins": result["hypothesis_origins"],
        "search_results": result["search_results"],
        "metrics": result["metrics"], "audit": result["audit"],
        "trace": result["trace"],
        "config": {"mode": args.mode, "model": reasoner.model, "max_rounds": max_rounds,
                   "countercheck": countercheck, "baseline": args.baseline,
                   "market_commentary": args.market_commentary,
                   "earnings_check": args.earnings_check,
                   "tested_attribution": not (args.baseline or args.legacy_conclusion),
                   "compact_context": reasoner.compact_context,
                   "progressive_discovery": reasoner.progressive_discovery,
                   "tool_policy": args.tool_policy,
                   "input": "replay" if replay else "company_and_date" if discovery else
                   "live_market" if args.event else "prepared_case"},
        "model_usage": reasoner.usage,
    }
    if discovery:
        state["discovery"] = discovery
    if replay is not None:
        state["config"]["replay_digest"] = replay.digest()
        state["config"]["replay_first_action"] = args.replay_first_action
    if routing_prior is not None:
        state["config"]["routing_prior"] = routing_prior.model_dump(mode="json")
    if "earnings" in result:
        state["earnings"] = result["earnings"]
    if "attribution" in result:
        state["attribution"] = result["attribution"]
    with (live.step("write_report") if live else nullcontext({})) as step:
        report_path = save_run(args.output, case.case_id, state,
                               render_report(result, model=reasoner.model, discovery=discovery))
        step.update(report_path=str(report_path))
    return {"case_id": case.case_id, "conclusion": result["conclusion"].status, "report_path": str(report_path)}


if __name__ == "__main__":
    main()
