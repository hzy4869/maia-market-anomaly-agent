import argparse
import json
import os
from datetime import date, datetime, timezone
from pathlib import Path

import httpx
from dotenv import load_dotenv

from .commentary import MarketCommentarySearch
from .discovery import discover_case
from .graph import build_graph
from .investigation_tools import InvestigationTools
from .market import EarningsEvent, build_market_case
from .models import Case, Investigation
from .providers import LocalEvidenceStore
from .reasoning import APIReasoner, DeepSeekReasoner
from .report import render_discovery, render_report, render_steps


def save_run(root, run_id, state, report):
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = root / f"{run_id}_{timestamp}"
    output.mkdir(parents=True, exist_ok=False)
    (output / "state.json").write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    (output / "report.md").write_text(report, encoding="utf-8")
    print(f"Report: {(output / 'report.md').resolve()}")


def main():
    parser = argparse.ArgumentParser(description="MAIA evidence-led investigation")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("case", type=Path, nargs="?", help="Prepared case JSON file")
    source.add_argument("--event", type=Path, help="Load US daily closes and a filing from an event JSON")
    source.add_argument("--company", help="Find a nearby disclosure for a US ticker or company name")
    parser.add_argument("--date", type=date.fromisoformat, help="Target date (YYYY-MM-DD) for --company")
    reasoners = {"deepseek": DeepSeekReasoner, "api": APIReasoner}
    parser.add_argument("--mode", choices=reasoners, default="deepseek",
                        help="Inference backend (default: deepseek)")
    parser.add_argument("--max-rounds", type=int, default=2)
    parser.add_argument("--no-countercheck", action="store_true", help="Ablation: skip critique node")
    parser.add_argument("--market-commentary", action="store_true",
                        help="Search multiple publisher channels during follow-up (uses DeepSeek Search)")
    parser.add_argument("--earnings-check", action="store_true",
                        help="Verify quarterly revenue and EPS against dated pre-release estimates")
    parser.add_argument("--tool-policy", choices=("dynamic", "fixed"),
                        help="Run one tool per round using dynamic selection or a fixed comparison sequence")
    parser.add_argument("--baseline", action="store_true",
                        help="Run one model call with all eligible case evidence")
    parser.add_argument("--output", type=Path, default=Path("runs"))
    args = parser.parse_args()
    if (args.company is None) != (args.date is None):
        parser.error("--company and --date must be used together")
    if args.market_commentary and (args.baseline or args.max_rounds == 0):
        parser.error("--market-commentary requires follow-up rounds")
    if args.earnings_check and args.baseline:
        parser.error("--earnings-check adds extraction to the investigation and is incompatible with --baseline")
    if args.tool_policy and (args.baseline or args.earnings_check or args.max_rounds == 0):
        parser.error("--tool-policy needs follow-up rounds and cannot be combined with --baseline or --earnings-check")
    load_dotenv()
    try:
        reasoner = reasoners[args.mode]()
        needs_search = args.market_commentary or args.earnings_check
        search_key = os.getenv("DEEPSEEK_API_KEY", "").strip() if needs_search or args.tool_policy else ""
        if needs_search and not search_key:
            raise ValueError("Set DEEPSEEK_API_KEY to enable publisher searches")
        discovery = None
        if args.company is not None:
            with httpx.Client(timeout=20, follow_redirects=False) as client:
                case, discovery = discover_case(client, args.company, args.date, reasoner.assess_disclosure)
            if case is None:
                save_run(args.output, f"discovery_{args.date.isoformat()}", {
                    "case": None, "discovery": discovery, "model_usage": reasoner.usage,
                    "config": {"mode": args.mode, "model": reasoner.model, "input": "company_and_date"},
                }, f"# MAIA Discovery: {discovery['ticker']}\n\n"
                   f"{render_steps(discovery=discovery)}\n\n{render_discovery(discovery)}")
                return
        elif args.event:
            event = EarningsEvent.model_validate_json(args.event.read_text(encoding="utf-8-sig"))
            with httpx.Client(timeout=20, follow_redirects=False) as client:
                case = build_market_case(event, client)
        else:
            case = Case.model_validate_json(args.case.read_text(encoding="utf-8-sig"))
        max_rounds = 0 if args.baseline else args.max_rounds
        countercheck = not (args.baseline or args.no_countercheck)
        reasoner.allow_search = max_rounds > 0 and args.tool_policy != "fixed"
        reasoner.allow_market_commentary = args.market_commentary
        with httpx.Client(timeout=12, follow_redirects=False) as client:
            commentary = MarketCommentarySearch(client, search_key) if args.market_commentary else None
            previews = MarketCommentarySearch(client, search_key) if args.earnings_check else None
            tools = InvestigationTools(client, reasoner, search_key, os.getenv("FMP_API_KEY", "").strip()) \
                if args.tool_policy else None
            if args.tool_policy == "dynamic":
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
                                tools=tools, tool_policy=args.tool_policy)
            # print("Investigation graph (--> fixed, -.-> conditional):")
            # for edge in graph.get_graph().edges:
            #     arrow = "-.->" if edge.conditional else "-->"
            #     print(f"  {edge.source} {arrow} {edge.target}")
            # print(flush=True)
            result = graph.invoke({"case": case, "investigation": Investigation()},
                                  config={"recursion_limit": 40})
    except Exception as exc:
        # Never dump API client configuration or environment variables.
        parser.exit(1, f"Investigation failed ({type(exc).__name__}): {str(exc)[:500]}\n")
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
                   "tool_policy": args.tool_policy,
                   "input": "company_and_date" if discovery else "live_market" if args.event else "prepared_case"},
        "model_usage": reasoner.usage,
    }
    if discovery:
        state["discovery"] = discovery
    if "earnings" in result:
        state["earnings"] = result["earnings"]
    save_run(args.output, case.case_id, state, render_report(result, model=reasoner.model, discovery=discovery))


if __name__ == "__main__":
    main()
