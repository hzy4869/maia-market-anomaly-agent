"""Execute the read-only tools used during hypothesis testing."""

import hashlib
import math
import re
from datetime import date, datetime, time
from statistics import median
from zoneinfo import ZoneInfo

import httpx

from .commentary import MarketCommentarySearch
from .earnings import (GUIDANCE_METRICS, EarningsExtraction, compare_earnings,
                       issuer_guidance_candidates, reported_period)
from .event_study import SOURCE, collect_event_history, evaluate_event
from .market import PEER_GROUPS, daily_closes
from .models import Evidence
from .public_calls import fetch_public_call


EASTERN = ZoneInfo("America/New_York")
FMP_TRANSCRIPT_URL = "https://financialmodelingprep.com/stable/earning-call-transcript"
FIXED_SEQUENCE = ("compare_peer_returns", "check_earnings_expectation", "search_earnings_call")
SPECIALIZED_TOOLS = (*FIXED_SEQUENCE, "estimate_abnormal_return")
GUIDANCE_TERMS = {
    "capex": "capital expenditures capex outlook",
    "operating_expenses": "operating expenses guidance outlook",
    "gross_margin": "gross margin GAAP non GAAP guidance",
    "revenue_guidance": "total revenue guidance outlook",
}


def run_earnings_check(case, reasoner, existing, preview_search=None, *, metric=None, fiscal_period=None):
    # A single quarterly preview often reports both metrics. Use the same lookup for
    # fixed and targeted quarterly tests, then restrict extraction and comparison.
    query = "quarterly revenue adjusted EPS analyst consensus preview"
    if metric in GUIDANCE_METRICS:
        query = f"{GUIDANCE_TERMS[metric]} {fiscal_period or ''} analyst consensus preview"
    found, attempts = preview_search.earnings_previews(case, query) if preview_search else ([], [])
    corpus = {}
    for item in [*existing, *case.evidence, *found]:
        if (item.updated_at or item.published_at) <= case.cutoff_at and item.published_at <= case.cutoff_at:
            corpus.setdefault(item.id, item)
    filings = [e for e in corpus.values() if e.kind == "filing" and e.published_at >= case.event_at]
    previews = [e for e in corpus.values() if e.kind in {"news", "other"} and e.published_at < case.event_at
                and (e.updated_at is None or e.updated_at < case.event_at)]
    error = None
    extraction = EarningsExtraction()
    if filings or previews:
        try:
            options = {"metric": metric, "fiscal_period": fiscal_period} if metric or fiscal_period else {}
            extraction = reasoner.extract_earnings(case, filings + previews, **options)
        except RuntimeError as exc:
            error = str(exc)
    checks = compare_earnings(case, filings + previews, extraction,
                              metrics=(metric,) if metric else ("revenue", "eps"), fiscal_period=fiscal_period)
    if metric in GUIDANCE_METRICS and fiscal_period and not any(
        row["side"] == "actual" for row in checks["observations"]
    ):
        fallback = issuer_guidance_candidates(filings, metric, fiscal_period)
        if fallback:
            extraction = extraction.model_copy(update={"figures": [*extraction.figures, *fallback]})
            checks = compare_earnings(case, filings + previews, extraction, (metric,), fiscal_period)
    used = {row[key] for row in checks["observations"] for key in ("evidence_id", "period_evidence_id")}
    checks.update({"lookup_attempts": attempts, "filings_considered": len(filings),
                   "previews_considered": len(previews), "extraction_error": error,
                   "preview_sources": [item.model_dump(mode="json") for item in previews]})
    return [item for item in corpus.values() if item.id in used], checks


class InvestigationTools:
    def __init__(self, client, reasoner, search_key="", fmp_key=""):
        self.client = client
        self.reasoner = reasoner
        self.search_key = search_key
        self.fmp_key = fmp_key
        self.transcripts = {}
        self.public_calls = {}

    def catalog(self, case):
        tools = {"check_earnings_expectation": "Check a dated estimate against the SEC release. "
                 "Set metric to revenue, eps, revenue_guidance, capex, operating_expenses or gross_margin. "
                 "Use revenue for reported results and revenue_guidance for an upcoming quarter. "
                 "Set fiscal_period to Qn YYYY or FY YYYY when established from the case. "
                 "For guidance, use the period being guided, not the period just reported.",
                 "estimate_abnormal_return": "Use when testing whether the stock moved unusually after "
                 "accounting for historical sensitivity to the benchmark. Compares a raw spread with models "
                 "using the market and, where available, the sector ETF or a target-excluding peer basket. "
                 "Pre-event validation selects the benchmark. No additional parameters. Does not identify cause."}
        if case.ticker in PEER_GROUPS:
            sector, peers = PEER_GROUPS[case.ticker]
            tools["compare_peer_returns"] = f"Compare same-window closes against {sector} and {', '.join(peers)}."
        if self.fmp_key or self.search_key or any(e.kind == "transcript" for e in case.evidence):
            tools["search_earnings_call"] = ("Find verbatim remarks. Set fiscal_period to the reported Qn YYYY "
                                             "and query to the subject of the remarks, e.g. gross margin.")
        return tools

    def execute(self, case, request, existing):
        if request.tool == "compare_peer_returns":
            return self.compare_peer_returns(case)
        if request.tool == "estimate_abnormal_return":
            return self.estimate_abnormal_return(case)
        if request.tool == "search_earnings_call":
            return self.search_earnings_call(case, request.fiscal_period, request.query)
        if request.tool == "check_earnings_expectation":
            reported = reported_period(case)
            if (request.metric in {"revenue", "eps"} and request.fiscal_period
                    and reported and request.fiscal_period != reported):
                return [], {"status": "reported_period_mismatch", "reported_period": reported,
                            "reason": "Reported-period metrics must use the disclosed quarter. "
                                      "Use revenue_guidance for forward revenue."}
            search = MarketCommentarySearch(self.client, self.search_key) if self.search_key else None
            evidence, checks = run_earnings_check(case, self.reasoner, existing, search,
                                                 metric=request.metric, fiscal_period=request.fiscal_period)
            statuses = [row["status"] for row in checks["checks"]]
            completed = {"beat", "miss", "in_line", "guidance_above_estimate",
                         "guidance_below_estimate", "estimate_inside_guidance"}
            status = ("extraction_error" if checks["extraction_error"] else
                      "compared" if any(value in completed for value in statuses) else
                      statuses[0] if len(statuses) == 1 else "unresolved")
            return evidence, {"status": status, **checks}
        raise ValueError(f"Unknown investigation tool {request.tool}")

    def estimate_abnormal_return(self, case):
        sector, peers = PEER_GROUPS.get(case.ticker, (None, ()))
        history, failures = collect_event_history(case, self.client, sector, peers)
        result = evaluate_event(case, history, sector, peers)
        result["fetch_failures"] = failures
        if result["status"] != "compared":
            return [], result
        chosen = result["models"][result["selected_model"]]
        raw = result["models"]["raw_market_adjusted"]
        start, end = result["event_window"]
        text = (
            f"Close-to-close {start} to {end}. Stock return {result['event_stock_return']:+.2%}; "
            f"raw market spread {raw['abnormal_return']:+.2%}. "
            f"Pre-event validation selected {result['selected_model']} (benchmark-implied return "
            f"{chosen['expected_return']:+.2%}, "
            f"abnormal return {chosen['abnormal_return']:+.2%}). "
            f"{chosen['historical_lower_tail_count']} of {result['reference_returns']} prior holdout residuals "
            f"were at or below the event residual. Factor moves outside the model fit range: "
            f"{', '.join(chosen['outside_fit_range']) or 'none'}. {result['interpretation']}"
        )
        return [Evidence(id=f"EVENT-{case.ticker}-{start}-{end}", kind="market",
                         title=f"{case.ticker} abnormal return against pre-event models", text=text,
                         source=SOURCE, published_at=case.prices.end_at,
                         url=f"https://finance.yahoo.com/quote/{case.ticker}/history/")], result

    def compare_peer_returns(self, case):
        config = PEER_GROUPS.get(case.ticker)
        if config is None:
            return [], {"status": "no_peer_group", "reason": "No industry and peer mapping for this ticker."}
        sector, peers = config
        start, end = (point.astimezone(EASTERN).date() for point in (case.prices.start_at, case.prices.end_at))
        if start >= end:
            return [], {"status": "invalid_window", "reason": "Daily-close comparison needs distinct sessions."}
        quotes, missing = {}, {}
        for ticker in (case.ticker, sector, *peers):
            try:
                closes = daily_closes(self.client, ticker, start, end)
                first, last = closes.get(start), closes.get(end)
                if not all(isinstance(value, (int, float)) and math.isfinite(value) and value > 0
                           for value in (first, last)):
                    missing[ticker] = "missing_session_close"
                    continue
                quotes[ticker] = {"start_close": first, "end_close": last, "return": last / first - 1}
            except httpx.HTTPStatusError as exc:
                missing[ticker] = f"HTTP {exc.response.status_code}"
            except (httpx.RequestError, ValueError, KeyError, TypeError, IndexError):
                missing[ticker] = "market_data_unavailable"
        stock = quotes.get(case.ticker)
        sector_quote = quotes.get(sector)
        peer_returns = [quotes[ticker]["return"] for ticker in peers if ticker in quotes]
        sector_spread = stock["return"] - sector_quote["return"] if stock and sector_quote else None
        # At least two price series are required to report a peer-group median.
        peer_spread = stock["return"] - median(peer_returns) if stock and len(peer_returns) >= 2 else None
        result = {
            "status": "compared" if sector_spread is not None and peer_spread is not None else
            "partial" if sector_spread is not None or peer_spread is not None else "missing_data",
            "start": start.isoformat(), "end": end.isoformat(), "sector_etf": sector, "peers": list(peers),
            "quotes": quotes, "missing": missing, "stock_minus_sector": sector_spread,
            "stock_minus_peer_median": peer_spread, "peer_count": len(peer_returns),
        }
        if result["status"] == "missing_data":
            return [], result
        changes = ", ".join(f"{ticker}: {quote['return']:+.2%}" for ticker, quote in quotes.items())
        spreads = [
            f"stock minus {name}: {value * 100:+.2f} percentage points"
            for name, value in ((sector, sector_spread), ("peer median", peer_spread)) if value is not None
        ]
        item = Evidence(id=f"PEERS-{case.ticker}-{start}-{end}", kind="market",
                        title=f"{case.ticker} same-window sector and peer returns",
                        text=f"USD close-to-close returns from {start} to {end}. {changes}. "
                             + "; ".join(spreads) + ". This is a raw comparison without beta adjustment.",
                        source="Yahoo Finance daily closes (Close column)", published_at=case.prices.end_at,
                        url=f"https://finance.yahoo.com/quote/{case.ticker}/history/")
        return [item], result

    def search_earnings_call(self, case, fiscal_period, query):
        if not fiscal_period or not re.fullmatch(r"Q[1-4] 20\d{2}", fiscal_period):
            return [], {"status": "invalid_arguments", "reason": "A reported quarter such as Q2 2025 is required."}
        quarter, year = int(fiscal_period[1]), int(fiscal_period[-4:])
        source = self._transcript(case, fiscal_period, year, quarter)
        if isinstance(source, str):
            return [], {"status": source, "fiscal_period": fiscal_period}
        source, anchor = source
        terms = {w for w in re.findall(r"\w+", query.casefold()) if len(w) > 2 or w == "ai"}
        blocks = [" ".join(line.split()) for line in source.text.splitlines() if line.strip()]
        if len(blocks) == 1:
            blocks = re.split(r"(?<=[.!?])\s+", blocks[0])
        passages = []
        speaker = source.author
        for line in blocks:
            byline = re.match(r"^([A-Za-z][A-Za-z .,'’\-]{0,65})(?::(?:$|\s)| -- )", line)
            if byline:
                speaker = byline[1]
                if " -- " in line and len(line.split()) <= 12:
                    if "analyst" in line[byline.end():].casefold():
                        speaker += " (analyst)"
                    continue
            score = len(terms & set(re.findall(r"\w+", line.casefold())))
            if score:
                passages.append((score, speaker, line))
        ranked = sorted(passages, key=lambda row: -row[0])
        found = []
        for _, speaker, line in ranked:
            words = line.split()
            excerpt_size = 25 if source.id.startswith("PUBLIC-") else 70
            excerpts = (" ".join(words[start:start + excerpt_size])
                        for start in range(max(1, len(words) - excerpt_size + 1)))
            quote = max(excerpts, key=lambda text: (len(terms & set(re.findall(r"\w+", text.casefold()))),
                                                    text.endswith((".", "?", "!"))))
            fingerprint = hashlib.sha256(f"{source.id}:{quote}".encode()).hexdigest()[:16]
            item = source.model_copy(update={"id": f"CALL-{fingerprint}", "text": quote, "author": speaker})
            if item not in found:
                found.append(item)
            if len(found) == 3:
                break
        return found + ([anchor] if found and anchor is not None else []), {
            "status": "matched" if found else "no_relevant_excerpt", "fiscal_period": fiscal_period,
            "matches": len(found), "availability": source.published_at.isoformat(),
            "source": source.source,
            "public_call_anchor": anchor.id if anchor is not None else None,
        }

    def _public_call_anchor(self, case, period, vendor_date):
        try:
            call_date = date.fromisoformat(vendor_date[:10])
        except (TypeError, ValueError):
            return None, None
        if call_date != case.event_at.astimezone(EASTERN).date() or reported_period(case) != period:
            return None, None
        # A public same-day webcast can establish availability of the remarks independently
        # of when the transcript vendor wrote them down. Use the whole call day conservatively.
        latest = datetime.combine(call_date, time.max, EASTERN)
        date_pattern = rf"{call_date:%B}\s+{call_date.day}\b(?:,\s*{call_date.year})?"
        notice = re.compile(rf"(?:conference call|live webcast).{{0,220}}?\b(?:today\b|{date_pattern})", re.I)
        for item in case.evidence:
            if (item.kind == "filing" and item.published_at == case.event_at
                    and "live webcast" in item.text.lower()
                    and notice.search(" ".join(item.text.split()))):
                return latest, item
        return None, None

    def _transcript(self, case, period, year, quarter):
        for item in case.evidence:
            if (item.kind == "transcript" and period in item.period_context
                    and case.event_at <= item.published_at <= case.cutoff_at
                    and (item.updated_at is None or item.updated_at <= case.cutoff_at)):
                return item, None
        result = self._fmp_transcript(case, period, year, quarter)
        if not isinstance(result, str) or not self.search_key:
            return result
        key = case.case_id, case.event_at, case.cutoff_at, period
        if key not in self.public_calls:
            self.public_calls[key] = fetch_public_call(self.client, self.search_key, case, period)
        public = self.public_calls[key]
        return public if isinstance(public, str) else (public, None)

    def _fmp_transcript(self, case, period, year, quarter):
        if not self.fmp_key:
            return "not_configured"
        key = case.ticker, year, quarter
        if key not in self.transcripts:
            try:
                rows = self.client.get(FMP_TRANSCRIPT_URL, params={
                    "symbol": case.ticker, "year": year, "quarter": quarter, "apikey": self.fmp_key,
                }, follow_redirects=False).raise_for_status().json()
            except httpx.HTTPStatusError as exc:
                return f"provider_http_{exc.response.status_code}"
            except (httpx.RequestError, ValueError):
                return "provider_error"
            if not isinstance(rows, list):
                return "invalid_provider_response"
            self.transcripts[key] = rows
        for row in self.transcripts[key]:
            if (not isinstance(row, dict) or row.get("symbol") != case.ticker
                    or str(row.get("year")) != str(year) or str(row.get("quarter")) != str(quarter)
                    or not isinstance(row.get("content"), str) or not row["content"].strip()):
                continue
            # The call date alone does not establish when a vendor transcript was available.
            published = row.get("publishedAt") or row.get("published_at")
            anchor = None
            try:
                available_at = datetime.fromisoformat(published.replace("Z", "+00:00"))
            except (AttributeError, TypeError, ValueError):
                available_at = None
            if available_at is None or available_at.utcoffset() is None:
                available_at, anchor = self._public_call_anchor(case, period, row.get("date"))
                if available_at is None:
                    return "unverified_availability"
            if not case.event_at <= available_at <= case.cutoff_at:
                return "outside_event_window"
            item = Evidence(id=f"FMP-{case.ticker}-{year}-Q{quarter}", kind="transcript",
                            title=f"{case.ticker} earnings call {period}", text=row["content"],
                            source=("Financial Modeling Prep; speech availability from SEC webcast notice"
                                    if anchor else "Financial Modeling Prep"), published_at=available_at,
                            period_context=[period], url=f"{FMP_TRANSCRIPT_URL}?symbol={case.ticker}&year={year}&quarter={quarter}")
            return item, anchor
        return "no_transcript"
