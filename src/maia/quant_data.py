"""Collect a fixed US earnings cohort and preserve executable return windows."""

import re
from bisect import bisect_right
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from math import isfinite

import exchange_calendars as calendars
import httpx
from pydantic import Field, model_validator

from .discovery import EASTERN, SEC_COMPANIES, SecDisclosures, resolve_company
from .market import daily_chart
from .models import Case, PriceWindow, Record


class StudySpec(Record):
    universe: dict[str, str] = Field(min_length=1)
    start: date
    end: date
    holdout_from: date
    min_drop: float = Field(default=.05, gt=0, lt=1)
    holding_sessions: int = Field(default=5, ge=1, le=30)
    signal_delay_minutes: int = Field(default=30, ge=0, le=1440)
    round_trip_bps: float = Field(default=20, ge=0, le=1000)

    @model_validator(mode="after")
    def check_spec(self):
        if not self.start < self.holdout_from <= self.end:
            raise ValueError("Require start < holdout_from <= end")
        if any(ticker == benchmark or not all(re.fullmatch(r"[A-Z][A-Z0-9.-]{0,11}", symbol)
                                               for symbol in (ticker, benchmark))
               for ticker, benchmark in self.universe.items()):
            raise ValueError("Use distinct uppercase US symbols for issuer and benchmark")
        return self


@dataclass(frozen=True)
class DailyHistory:
    opens: dict[date, float]
    closes: dict[date, float]
    dividends: dict[date, float]
    splits: set[date]


def is_financial_release(evidence):
    # Item 2.02 also covers releases such as industry-specific operating statistics.
    documents = {}
    for item in evidence:
        if item.kind == "filing":
            documents.setdefault(item.url or item.id, []).append(item.text)
    return any(re.search(r"\bquarter(?:ly)?\b", text, re.I)
               and re.search(r"\b(?:revenues?|net sales|total sales)\b", text, re.I)
               and re.search(r"\b(?:per (?:diluted )?(?:common )?share|(?:adjusted |diluted )?EPS|"
                             r"(?:consolidated )?statements of (?:operations|income))\b", text, re.I)
               for text in (" ".join(parts) for parts in documents.values()))


def _market_date(timestamp):
    return datetime.fromtimestamp(timestamp, timezone.utc).astimezone(EASTERN).date()


def history(client, symbol, start, end):
    data = daily_chart(client, symbol.replace(".", "-"), start, end, corporate_actions=True)
    dates = [_market_date(item) for item in data["timestamp"]]
    quote = data["indicators"]["quote"][0]
    actions = data.get("events", {})
    dividends = {}
    for row in actions.get("dividends", {}).values():
        day = _market_date(row["date"])
        dividends[day] = dividends.get(day, 0) + row["amount"]
    return DailyHistory(
        {day: price for day, price in zip(dates, quote["open"]) if price and price > 0 and isfinite(price)},
        {day: price for day, price in zip(dates, quote["close"]) if price and price > 0 and isfinite(price)},
        dividends, {_market_date(item["date"]) for item in actions.get("splits", {}).values()},
    )


def sessions_between(start, end, holding_sessions):
    first = start - timedelta(days=14)
    last = end + timedelta(days=3 * holding_sessions + 14)
    exchange = calendars.get_calendar("XNYS", start=first - timedelta(days=7), end=last + timedelta(days=7))
    return [(exchange.session_open(day).to_pydatetime(), exchange.session_close(day).to_pydatetime())
            for day in exchange.sessions_in_range(first, last)]


def get_outcome(sessions, opening_times, signal_at, spec, stock, benchmark, observed_at):
    first = bisect_right(opening_times, signal_at)
    last = first + spec.holding_sessions - 1
    if last >= len(sessions) or sessions[last][1] >= observed_at:
        return None, "unrealized_horizon"
    entry, exit_ = sessions[first][0], sessions[last][1]
    entry_date, exit_date = (moment.astimezone(EASTERN).date() for moment in (entry, exit_))
    if any(entry_date <= day <= exit_date for series in (stock, benchmark) for day in series.splits):
        return None, "split_in_holding_window"
    if any(entry_date not in series.opens or exit_date not in series.closes for series in (stock, benchmark)):
        return None, "missing_execution_price"
    cash = [sum(amount for day, amount in series.dividends.items() if entry_date < day <= exit_date)
            for series in (stock, benchmark)]
    returns = [(series.closes[exit_date] + dividend) / series.opens[entry_date] - 1
               for series, dividend in zip((stock, benchmark), cash)]
    return {"entry_at": entry.isoformat(), "exit_at": exit_.isoformat(), "stock_return": returns[0],
            "benchmark_return": returns[1], "relative_return": returns[0] - returns[1],
            "stock_open": stock.opens[entry_date], "stock_exit_close": stock.closes[exit_date],
            "benchmark_open": benchmark.opens[entry_date], "benchmark_exit_close": benchmark.closes[exit_date],
            "stock_cash_dividend": cash[0], "benchmark_cash_dividend": cash[1]}, "ready"


def collect(spec, client, assess, *, on_event=None, now=None, assessment_workers=1):
    pool = ThreadPoolExecutor(max_workers=assessment_workers) if assessment_workers > 1 else nullcontext()
    with pool as executor:
        return _collect(spec, client, assess, on_event=on_event, now=now, executor=executor)


def _collect(spec, client, assess, *, on_event, now, executor):
    observed_at = now or datetime.now(timezone.utc)
    if spec.end > observed_at.astimezone(EASTERN).date():
        raise ValueError("Study end cannot be in the future")
    sec = SecDisclosures(client)
    companies = list(sec.get(SEC_COMPANIES).json().values())
    sessions = sessions_between(spec.start, spec.end, spec.holding_sessions)
    openings, closings = zip(*sessions)
    first = openings[0].astimezone(EASTERN).date()
    last = min(closings[-1].astimezone(EASTERN).date(), observed_at.astimezone(EASTERN).date())
    series = {}
    coverage = []
    events = []
    pending = []
    provider_errors = (httpx.HTTPError, ValueError, RuntimeError, KeyError)

    def record(row, status):
        row["status"] = status
        coverage.append(row)
        if on_event:
            on_event(row)

    for ticker, benchmark in sorted(spec.universe.items()):
        try:
            company = resolve_company(companies, ticker)
            filings = sec.disclosures(company, spec.start, spec.end, earnings_only=True)
        except provider_errors as exc:
            record({"ticker": ticker, "stage": "filing_list", "error": type(exc).__name__}, "source_error")
            continue
        record({"ticker": ticker, "stage": "filing_list", "count": len(filings)}, "scanned")
        try:
            for symbol in (ticker, benchmark):
                if symbol not in series:
                    series[symbol] = history(client, symbol, first, last)
        except provider_errors as exc:
            record({"ticker": ticker, "stage": "price_window", "error": type(exc).__name__}, "source_error")
            continue
        stock, industry = series[ticker], series[benchmark]
        for filing in sorted(filings, key=lambda item: (item.accepted, item.accession)):
            row = {"ticker": ticker, "accession": filing.accession, "filing_at": filing.accepted.isoformat(),
                   "stage": "eligibility"}
            index = bisect_right(closings, filing.accepted)
            if index == 0 or index >= len(closings) or closings[index] >= observed_at:
                record(row, "reaction_close_unavailable")
                continue
            before, reaction = closings[index - 1:index + 1]
            dates = tuple(moment.astimezone(EASTERN).date() for moment in (before, reaction))
            if any(dates[1] in item.splits for item in (stock, industry)):
                record(row, "split_in_reaction_window")
                continue
            if any(day not in item.closes for day in dates for item in (stock, industry)):
                record(row, "missing_reaction_price")
                continue
            old, new = (stock.closes[day] for day in dates)
            market_old, market_new = (industry.closes[day] for day in dates)
            stock_return = new / old - 1
            relative = stock_return - (market_new / market_old - 1)
            row.update(reaction_at=reaction.isoformat(), stock_return=stock_return, relative_return=relative)
            if stock_return > -spec.min_drop:
                record(row, "drop_below_cutoff")
                continue
            try:
                evidence = sec.evidence(company, filing)
                if not evidence:
                    record(row, "unreadable_disclosure")
                    continue
                if not is_financial_release(evidence):
                    record(row, "item_2_02_without_financial_results")
                    continue
                assessment = executor.submit(assess, ticker, evidence) if executor else assess(ticker, evidence)
            except provider_errors as exc:
                record({**row, "error": type(exc).__name__}, "source_error")
                continue
            prices = PriceWindow(start_at=before, end_at=reaction, stock_start=old, stock_end=new,
                                 benchmark_start=market_old, benchmark_end=market_new,
                                 benchmark_ticker=benchmark, source="Yahoo Finance daily Open/Close")
            pending.append((row, filing, prices, evidence, assessment))

    included_windows = set()
    for row, filing, prices, evidence, assessment in pending:
        ticker = row["ticker"]
        reaction = prices.end_at
        key = (ticker, reaction)
        if key in included_windows:
            record(row, "duplicate_reaction_window")
            continue
        try:
            assessment = assessment.result() if executor else assessment
        except provider_errors as exc:
            record({**row, "error": type(exc).__name__}, "source_error")
            continue
        if assessment.claim is None:
            record(row, "no_favorable_disclosure")
            continue
        anchor = next((item for item in evidence if item.id == assessment.evidence_id), None)
        exact = " ".join(assessment.quote.split())
        if anchor is None or exact not in anchor.text:
            record(row, "unverified_favorable_quote")
            continue
        case = Case(case_id=f"{re.sub(r'[^a-z0-9]+', '_', ticker.lower())}_{filing.accession}", ticker=ticker,
                    event_at=filing.accepted, cutoff_at=reaction, positive_claim=exact, positive_evidence_ids=[anchor.id],
                    prices=prices, evidence=evidence)
        signal = reaction + timedelta(minutes=spec.signal_delay_minutes)
        outcome, outcome_status = get_outcome(sessions, openings, signal, spec, series[ticker],
                                              series[prices.benchmark_ticker], observed_at)
        events.append({"case": case.model_dump(mode="json"), "signal_at": signal.isoformat(),
                       "outcome": outcome, "outcome_status": outcome_status})
        included_windows.add(key)
        record(row, "eligible")
    return {"version": 1, "spec": spec.model_dump(mode="json"), "collected_at": observed_at.isoformat(),
            "events": events, "coverage": coverage}
