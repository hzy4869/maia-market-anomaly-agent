from decimal import Decimal

from .graph import State


def render_discovery(audit: dict) -> str:
    rows = audit["candidates"]
    selected = next((row for row in rows if row["status"] == "selected"), None)
    statuses = {
        "price_did_not_decline": "Price did not decline",
        "no_positive_disclosure": "No qualifying positive fact in retrieved documents",
        "missing_stock_price": "Missing stock close",
        "missing_benchmark_price": "Missing benchmark close",
        "waiting_for_close": "Post-disclosure close unavailable yet",
        "unreadable_filing": "No usable filing text",
        "selected": "Selected",
    }
    lines = ["## Company and date search", "",
             f"Company: {audit['company']} ({audit['ticker']})",
             f"Target date: {audit['target_date']} (New York)",
             f"Search range: {audit['search_start']} to {audit['search_end']}",
             f"Candidate SEC filings in range: {audit['filing_count']}", ""]
    if selected:
        lines += [f"Selected SEC filing {selected['accession']}, {selected['distance_days']} calendar day(s) from the target.",
                  f"Verified source excerpt ([SEC document]({selected['source']}))", "",
                  f"> {' '.join(selected['positive_quote'].split())}", ""]
    else:
        lines += ["No qualifying disclosure with an observed decline was found.", ""]
    if any(row["status"] in {"missing_stock_price", "missing_benchmark_price",
                             "waiting_for_close", "unreadable_filing"} for row in rows):
        lines += ["Some candidates could not be evaluated. See the statuses below.", ""]
    if rows:
        lines += ["| Accepted (UTC) | Accession | Days from target | Stock return | Result |",
                  "| --- | --- | ---: | ---: | --- |"]
        for row in rows:
            change = f"{row['stock_return']:.2%}" if "stock_return" in row else "—"
            lines.append(f"| {row['accepted_at']} | {row['accession']} | {row['distance_days']} | "
                         f"{change} | {statuses[row['status']]} |")
        lines.append("")
    return "\n".join(lines)


def render_steps(state: State | None = None, discovery: dict | None = None) -> str:
    steps = []
    if discovery:
        candidates = discovery["candidates"]
        selected = next((row for row in candidates if row["status"] == "selected"), None)
        outcome = (f"Selected {selected['accession']}, {selected['distance_days']} calendar day(s) from the target."
                   if selected else "No qualifying event was found. The investigation stopped here.")
        steps.append(("DISCOVERY", "Find the nearest qualifying disclosure", [
            f"Checked {len(candidates)} candidate(s) for a price decline and a favorable disclosure. {outcome}"
        ]))
    if state:
        for step in state["trace"]:
            node = step["node"]
            round_number = step.get("round", 0)
            if node == "validate_event":
                stock = state["metrics"]["stock_return"]
                outcome = "Opened the investigation." if stock < 0 else "Skipped hypothesis generation."
                steps.append(("VALIDATE", "Check the price move and initial evidence", [
                    f"Stock return {stock:.2%}. Loaded {len(step['evidence_ids'])} evidence item(s). {outcome}"
                ]))
            elif node == "verify_earnings":
                output = step["output"]
                compared = sum("difference" in row for row in output["checks"])
                steps.append(("EARNINGS CHECK", "Verify quarterly figures against dated expectations", [
                    f"Examined {output['filings_considered']} filing excerpt(s) and "
                    f"{output['previews_considered']} pre-release source(s). Compared {compared} pair(s)."
                ]))
            elif node in ("investigate", "countercheck"):
                output = step.get("output", {})
                ids = ", ".join(h["id"] for h in output.get("hypotheses", [])) or "none"
                searches = len(output.get("searches", []))
                if node == "countercheck":
                    label, title = "COUNTERCHECK", f"Challenge the explanations after round {round_number}"
                elif round_number:
                    label, title = "REASSESS", f"Evaluate the evidence from search round {round_number}"
                else:
                    label, title = "PLAN", "Form initial hypotheses and plan tests"
                details = [f"Active hypotheses: {ids}. Proposed searches: {searches}."]
                for key, description in (("added_hypothesis_ids", "Added using newly retrieved evidence"),
                                         ("retired_hypothesis_ids", "Retired")):
                    if step.get(key):
                        details.append(f"- {description}: {', '.join(step[key])}")
                for result in step.get("assessed_searches", []):
                    citations = ", ".join(result["assessment_ids"])
                    details.append(f"- **{result['id']} · {result['result']}** — {result['assessment']}"
                                   + (f" ({citations})" if citations else ""))
                steps.append((label, title, details))
            elif node == "retrieve":
                results = step.get("search_results", [])
                details = [f"Ran {len(step['queries'])} search(es) and added "
                           f"{len(step['new_evidence_ids'])} evidence item(s)."]
                for result in results:
                    target = result["hypothesis_id"] or "General"
                    test = f" · {result['test']} test" if result["test"] else ""
                    via = result["tool"]
                    if via == "market_commentary" or result["time_window"] == "pre_event_expectations":
                        via += f" / {result['time_window']}"
                    evidence = ", ".join(result["new_evidence_ids"]) or "no new eligible evidence"
                    details.append(f"- **{result['id']} · {target}{test}** — {result['query']} ({via})")
                    if result["condition"]:
                        details.append(f"  - Condition: {result['condition']}")
                    details.append(f"  - Why search: {result['reason']} · Retrieved: {evidence}")
                    if matched := result.get("matched_filing_ids"):
                        details.append(f"  - Issuer filing passages matched to the market reaction: {', '.join(matched)}")
                    if output := result.get("tool_result"):
                        details.append(f"  - Tool outcome: **{output['status']}**")
                        if output.get("reason"):
                            details.append(f"  - {output['reason']}")
                    if contrast := result.get("contrast"):
                        details.append(f"  - Predicted for {target}: {contrast['expected_if_primary']}")
                        details.append(f"  - Predicted for {contrast['alternative_hypothesis_id']}: "
                                       f"{contrast['expected_if_alternative']}")
                    if routing := result.get("routing_decision"):
                        calibrated = routing.get("policy") == "calibrated"
                        gain_key = "expected_gain" if calibrated else "achievable_gain"
                        ranked = ", ".join(f"{item['action_id']}={item[gain_key]}" for item in routing["candidates"])
                        gain_label = "expected" if calibrated else "projected"
                        nomination = routing["model_nomination"] or "none"
                        details.append(f"  - Budgeted routing: selected {routing['selected']}; "
                                       f"model proposed {nomination}; {gain_label} coverage gains {ranked}.")
                steps.append(("SEARCH", f"Run follow-up searches · round {round_number}", details))
            elif node == "review":
                steps.append(("REVIEW", "Audit citations and open searches", [
                    f"Reviewed citations and recorded {len(set(step['issues']))} distinct audit note(s)."
                ]))
            elif node == "conclude":
                conclusion = step["output"]
                lead = conclusion["hypothesis_id"] or "none"
                steps.append(("CONCLUDE", "Compare the explanations and record the conclusion", [
                    f"Best-supported hypothesis: {lead}. Causal status: `{conclusion['status']}`."
                ]))
    lines = ["## Investigation steps", ""]
    for index, (label, title, details) in enumerate(steps, start=1):
        lines += [f"### {index:02d} · [{label}] {title}", "", details[0], ""]
        if len(details) > 1:
            lines += details[1:] + [""]
    return "\n".join(lines)


def render_earnings(earnings: dict, heading="Earnings surprise verification") -> str:
    lines = [f"## {heading}", "",
             "Each comparison uses one dated estimate and a compatible issuer disclosure. Guidance ranges "
             "retain both bounds. Beats and in-line results weigh against a shortfall relative to that estimate.", ""]
    if earnings["extraction_error"]:
        lines += [f"Extraction unavailable: {earnings['extraction_error']}", ""]
    for check in earnings["checks"]:
        metric = {"revenue": "Total revenue", "eps": "EPS", "capex": "Capital expenditures guidance",
                  "operating_expenses": "Operating expenses guidance", "revenue_guidance": "Revenue guidance",
                  "gross_margin": "Gross margin guidance"}[check["metric"]]
        status = check["status"].replace("_", " ")
        estimate = check.get("estimate")
        period = f" · {estimate['period']}" if estimate else ""
        lines += [f"### {metric}{period} · {status}", ""]
        if "missing" in check:
            lines.append(f"No verified figure for: {', '.join(check['missing'])}.")
        if "difference" in check:
            delta = f"{Decimal(check['difference']):+,f} {estimate['unit']}"
            pct = check["difference_pct"]
            pct_text = f" ({Decimal(pct):+.2f}% of the absolute estimate)" if pct is not None else ""
            lines.append(f"Actual minus estimate: **{delta}{pct_text}**.")
            if check["status"] in {"beat", "in_line"}:
                lines.append("This comparison weakens a shortfall explanation tied to this estimate.")
            elif check["status"] == "miss":
                lines.append("This comparison supports a shortfall relative to this estimate.")
        if "low_minus_estimate" in check:
            low = Decimal(check["low_minus_estimate"])
            high = Decimal(check["high_minus_estimate"])
            lines.append(f"Guidance bounds minus estimate: **{low:+,f} to {high:+,f} {check['difference_unit']}**.")
        options = check.get("actual_options", [])
        if "actual" in check:
            options = [check["actual"]]
        if estimate:
            lines += ["", _earnings_source(estimate)]
        if "missing" in check:
            options = [row for row in earnings["observations"] if row["metric"] == check["metric"]]
            if options:
                lines.append("")
        lines += [_earnings_source(row) for row in options] + [""]
    if earnings["rejected"]:
        lines += ["### Rejected extractions", ""]
        lines += [f"- {item['evidence_id']} · {item['metric']} · {item['side']} · {item['reason'].replace('_', ' ')}"
                  for item in earnings["rejected"]]
        lines.append("")
    if earnings["lookup_attempts"]:
        lines += ["### Pre-release search coverage", ""]
        lines += [f"- {item['channel']} · {item['status']} · {len(item['evidence_ids'])} source(s)"
                  + (f" · {item['error']}" if item.get("error") else "")
                  for item in earnings["lookup_attempts"]]
        lines.append("")
    return "\n".join(lines)


def _earnings_source(row):
    role = row.get("estimate_type", row["side"]).replace("_", " ")
    if "value" in row:
        price = f"{Decimal(row['value']):,f} {row['unit']}"
    else:
        low, high = Decimal(row["low"]), Decimal(row["high"])
        price = f"{low:,f} {row['unit']}" if low == high else f"{low:,f}–{high:,f} {row['unit']}"
        if row["side"] == "actual":
            role = "issuer guidance"
    reference = f"[{row['evidence_id']}]({row['url']})" if row["url"] else row["evidence_id"]
    revision = f" (updated {row['updated_at']})" if row.get("updated_at") else ""
    return (f"- {role.capitalize()} **{price}** · {row['period']} · {row['basis']} · "
            f"{row['source']} · {row['published_at']}{revision} · {reference} — “{row['quote']}”")


def render_peers(result: dict, search_id: str) -> list[str]:
    lines = [f"## Peer return comparison · {search_id}", "",
             f"Window: {result['start']} to {result['end']}. Industry ETF: {result['sector_etf']}.",
             "", "| Ticker | Initial close | Final close | Return |", "| --- | ---: | ---: | ---: |"]
    for ticker, quote in result["quotes"].items():
        lines.append(f"| {ticker} | {quote['start_close']:.2f} | {quote['end_close']:.2f} | {quote['return']:+.2%} |")
    lines.append("")
    for key, label in (("stock_minus_sector", "Stock minus ETF"), ("stock_minus_peer_median", "Stock minus peer median")):
        if result[key] is not None:
            lines.append(f"{label}: **{result[key] * 100:+.2f} percentage points**.")
    for ticker, note in result["missing"].items():
        lines.append(f"Missing {ticker}: {note}.")
    lines += ["These are raw close-to-close comparisons using the configured comparators.", ""]
    return lines


def render_event_study(result: dict, search_id: str) -> list[str]:
    labels = {"raw_market_adjusted": "Stock minus market", "market_ols": "Market model",
              "market_sector_ols": "Market + sector model", "market_peer_ols": "Market + peer basket model"}
    peers = ", ".join(result["peers_used"]) or "unavailable"
    lines = [f"## Quantitative event study · {search_id}", "",
             f"Window {result['event_window'][0]} to {result['event_window'][1]}. "
             f"Observed return **{result['event_stock_return']:+.2%}**. "
             f"Market proxy {result['market']}, sector proxy {result['sector_used'] or 'unavailable'}, "
             f"peer basket {peers}.", "",
             "| Specification | Expected return | Abnormal return | Pre-event selection MAE | "
             "Pre-event reference residuals ≤ event |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for key, row in result["models"].items():
        label = labels[key] + (" (selected)" if key == result["selected_model"] else "")
        lines.append(f"| {label} | {row['expected_return']:+.2%} | {row['abnormal_return']:+.2%} | "
                     f"{row['selection_mae']:.2%} | {row['historical_lower_tail_count']}/{result['reference_returns']} |")
    lines.append("")
    for sample in ("fit", "selection", "reference"):
        first, last = result[f"{sample}_window"]
        lines.append(f"- {sample.capitalize()} window {first} to {last}, {result[f'{sample}_returns']} returns.")
    selected = result["models"][result["selected_model"]]
    if selected["outside_fit_range"]:
        lines.append(f"- The event required extrapolation for {', '.join(selected['outside_fit_range'])}.")
    if result["ols_direction_agreement"] is False:
        lines.append("- The fitted models disagree on the direction of the abnormal return.")
    lines += ["", result["interpretation"], ""]
    return lines


def render_report(state: State, model: str | None = None, discovery: dict | None = None) -> str:
    c, m = state["case"], state["metrics"]
    lines = [f"# MAIA Investigation: {c.ticker}", "",
             "SYNTHETIC CASE — fictional company, prices and evidence." if c.synthetic else "Research prototype — hypotheses require review.",
             "", f"Event: {c.event_at.isoformat()}", f"Information cutoff: {c.cutoff_at.isoformat()}",
             "", f"Positive claim ({'from the SEC disclosure' if discovery else 'user supplied'}): {c.positive_claim}",
             f"Claim sources: {', '.join(c.positive_evidence_ids)}",
             "", f"Stock return: {m['stock_return']:.2%}",
             f"Benchmark return: {m['benchmark_return']:.2%}",
             f"Return difference: {m['excess_return'] * 100:.2f} percentage points", ""]
    if model and m["price_declined"]:
        lines += [f"Model: {model}", ""]
    if c.prices.source:
        lines += [f"Price source: {c.prices.source}",
                  f"Benchmark: {c.prices.benchmark_ticker or 'unspecified'}",
                  f"Price window: {c.prices.start_at.isoformat()} to {c.prices.end_at.isoformat()}", ""]
    if conclusion := state.get("conclusion"):
        lines += ["## Conclusion", ""]
        if conclusion.hypothesis_id:
            lines += [f"**Best-supported hypothesis: {conclusion.hypothesis_id}**", ""]
            rows = state.get("attribution", {}).get("candidates", [])
            if leading := next((row for row in rows if row["hypothesis_id"] == conclusion.hypothesis_id), None):
                lines += [leading["mechanism"], ""]
        lines += [conclusion.summary, ""]
        if conclusion.status == "inconclusive":
            lines.append("**Causal assessment: Inconclusive.**")
        elif conclusion.status == "leading":
            lines.append("**Causal assessment: Evidence favors this explanation.**")
        if conclusion.evidence_ids:
            lines.append(f"Evidence: {', '.join(conclusion.evidence_ids)}")
        if conclusion.key_gap:
            lines.append(f"Key evidence gap: {conclusion.key_gap}")
        lines.append("")
    if (attribution := state.get("attribution")) and attribution["candidates"]:
        lines += ["## Attribution checks", ""]
        strength = {3: "Issuer fact and independent market interpretation", 2: "Market interpretation",
                    1: "Disclosure or contextual evidence", 0: "Unresolved"}
        for row in attribution["candidates"]:
            lines.extend((f"### {row['hypothesis_id']} · {row['mechanism']}", "", f"{strength[row['strength']]}.", ""))
            for key, label in (("issuer_facts", "Issuer"), ("market_reactions", "Market reaction"),
                               ("conflicting_observations", "Conflicting observation"),
                               ("other_observations", "Observation from a different scope")):
                for span in row[key]:
                    lines.append(f"- **{label}** [{span['evidence_id']}] “{span['quote']}”")
            for pair in row["mismatched_pairs"]:
                issuer = ", ".join(pair["issuer_measures"]) or "measure unspecified"
                market = ", ".join(pair["market_measures"]) or "measure unspecified"
                lines.append(f"- **Unmatched scopes** [{pair['issuer_id']}] {issuer} "
                             f"({pair['issuer_horizon'] or 'period unspecified'}) · "
                             f"[{pair['market_id']}] {market} ({pair['market_horizon'] or 'period unspecified'})")
            for pair in row.get("unconfirmed_pairs", []):
                lines.append(f"- **Pair review did not confirm support** [{pair['issuer_id']}] · "
                             f"[{pair['market_id']}] {pair['reason']}")
            lines.append("")
    if discovery:
        lines += [render_discovery(discovery), ""]
    if not m["price_declined"]:
        lines += ["Price did not decline in the supplied window; anomaly investigation stopped.", ""]
    lines += [render_steps(state, discovery), ""]
    if "earnings" in state:
        lines += [render_earnings(state["earnings"]), ""]
    for request in state.get("search_results", []):
        if output := request.get("tool_result"):
            if request["tool"] == "check_earnings_expectation" and "checks" in output:
                lines += [render_earnings(output, f"Earnings comparison · {request['id']}"), ""]
            elif request["tool"] == "compare_peer_returns" and output.get("quotes"):
                lines += render_peers(output, request["id"])
            elif request["tool"] == "estimate_abnormal_return" and output["status"] == "compared":
                lines += render_event_study(output, request["id"])
    lines += ["## Candidate explanations", ""]
    hypotheses = state["investigation"].hypotheses
    # Evidence-count ordering is transparent; it is not a calibrated confidence score.
    for h in sorted(hypotheses, key=lambda h: -len(h.supporting_ids)):
        lines += [f"### {h.id}: {h.explanation}", "",
                  "Evidence status: " + ("has cited support; requires review" if h.supporting_ids else "insufficient evidence"),
                  f"Supporting IDs: {', '.join(h.supporting_ids) or 'none'}",
                  f"Opposing IDs: {', '.join(h.opposing_ids) or 'none found; not proof of absence'}",
                  "Missing: " + ("; ".join(h.missing) or "not specified")]
        if h.support_test:
            lines.append(f"Would support it: {h.support_test}")
        if h.weaken_test:
            lines.append(f"Would weaken it: {h.weaken_test}")
        lines.append("")
    discoveries = [(id_, origin) for id_, origin in state.get("hypothesis_origins", {}).items()
                   if origin["round"] > 0]
    if discoveries:
        active_ids = {h.id for h in hypotheses}
        lines += ["## Hypotheses raised by new evidence", ""]
        for id_, origin in discoveries:
            status = "retained for review" if id_ in active_ids else "removed from final candidates"
            lines += [f"### {id_}: {origin['explanation']}", "",
                      f"Introduced in round {origin['round']} ({origin['node']}); {status}.",
                      f"New evidence that prompted it: {', '.join(origin['trigger_ids'])}",
                      f"Would support it: {origin['support_test']}",
                      f"Would weaken it: {origin['weaken_test']}", ""]
    pending = state["audit"].get("unexecuted_searches", [])
    if pending:
        lines += ["## Follow-up searches left open", ""]
        lines.extend(f"- {r['hypothesis_id'] or 'General'}: {r['query']} ({r['reason']})" for r in pending)
        lines.append("")
    coverage = [item for step in state["trace"] for item in step.get("commentary_attempts", [])]
    if coverage:
        lines += ["## Market commentary coverage", ""]
        for item in coverage:
            counts = ", ".join(f"{reason}: {count}" for reason, count in item.get("counts", {}).items())
            ids = ", ".join(item["evidence_ids"])
            detail = " · ".join(part for part in (ids, counts, item.get("error")) if part)
            lines.append(f"- {item['hypothesis_id'] or 'General'} · {item['query']} · {item['channel']} · {item['time_window']} · "
                         f"{item['status']}" + (f" ({detail})" if detail else ""))
        lines.append("")
    lines += ["## Evidence ledger", ""]
    for e in state["evidence"]:
        lines += [f"### {e.id}: {e.title}", "", f"Source: {e.source}; published {e.published_at.isoformat()}"]
        if e.channel:
            lines.append(f"Channel: {e.channel}")
        if e.author:
            lines.append(f"Byline: {e.author}")
        lines += [f"URL: {e.url or 'local fixture'}", "", e.text, ""]
    lines += ["## Review", "", state["audit"]["note"], ""]
    lines += [f"- {issue}" for issue in dict.fromkeys(state["audit"]["issues"])]
    return "\n".join(lines) + "\n"
