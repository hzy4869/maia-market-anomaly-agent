"""Estimate abnormal returns against models fitted strictly before the event."""

import argparse
import json
import math
from datetime import date, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import exchange_calendars as calendars
import httpx
import numpy as np

from .market import PEER_GROUPS, daily_closes
from .models import Case


FIT_DAYS = 120
SELECTION_DAYS = 30
REFERENCE_DAYS = 60
EASTERN = ZoneInfo("America/New_York")
SOURCE = "Yahoo Finance daily closes (Close column)"


def _window(case):
    start, end = (value.astimezone(EASTERN).date() for value in (case.prices.start_at, case.prices.end_at))
    calendar = calendars.get_calendar("XNYS")
    if not calendar.first_session.date() <= start - timedelta(days=365) <= end <= calendar.last_session.date():
        return []
    if not calendar.is_session(start.isoformat()) or not calendar.is_session(end.isoformat()):
        return []
    if start >= end or calendar.next_session(start.isoformat()).date() != end:
        return []
    if (case.prices.start_at < calendar.session_close(start.isoformat())
            or case.prices.end_at < calendar.session_close(end.isoformat())):
        return []
    sessions = calendar.sessions_in_range((start - timedelta(days=365)).isoformat(), end.isoformat())
    required = FIT_DAYS + SELECTION_DAYS + REFERENCE_DAYS + 2
    return [session.date() for session in sessions[-required:]] if len(sessions) >= required else []


def _statistics(expected, stock):
    selection_end = FIT_DAYS + SELECTION_DAYS
    residuals = stock - expected
    reference = residuals[selection_end:-1]
    event = float(residuals[-1])
    lower_count = int(np.count_nonzero(reference <= event))
    return {
        "expected_return": float(expected[-1]), "abnormal_return": event,
        "selection_mae": float(np.mean(np.abs(residuals[FIT_DAYS:selection_end]))),
        "reference_mae": float(np.mean(np.abs(reference))),
        "historical_lower_tail_count": lower_count,
        "historical_lower_tail_fraction": (1 + lower_count) / (1 + len(reference)),
    }


def _fit(factors, stock, names):
    design = np.column_stack((np.ones(len(stock)), factors))
    train = design[:FIT_DAYS]
    coefficients, _, rank, _ = np.linalg.lstsq(train, stock[:FIT_DAYS], rcond=None)
    if rank != design.shape[1]:
        return None
    statistics = _statistics(design @ coefficients, stock)
    statistics["coefficients"] = dict(zip(("intercept", *names), coefficients.tolist()))
    statistics["outside_fit_range"] = [
        name for idx, name in enumerate(names, start=1)
        if not train[:, idx].min() <= design[-1, idx] <= train[:, idx].max()
    ]
    return statistics


def evaluate_event(case, closes, sector=None, peers=()):
    """Choose a benchmark on pre-event validation data and score the unseen event."""
    sessions = _window(case)
    if not sessions:
        return {"status": "unsupported_window", "reason": "Requires a single completed close-to-close session."}
    market = case.prices.benchmark_ticker or "SPY"
    if case.ticker == market:
        return {"status": "invalid_benchmark", "reason": "The benchmark must differ from the investigated stock."}
    peers = tuple(dict.fromkeys(ticker for ticker in peers if ticker not in {case.ticker, market, sector}))
    tickers = list(dict.fromkeys(ticker for ticker in (case.ticker, market, sector, *peers) if ticker))
    returns, missing = {}, {}
    for ticker in tickers:
        prices = [closes.get(ticker, {}).get(session) for session in sessions]
        absent = [
            session.isoformat() for session, price in zip(sessions, prices)
            if not isinstance(price, (float, int)) or not math.isfinite(price) or price <= 0
        ]
        if absent:
            missing[ticker] = absent
        else:
            array = np.asarray(prices, dtype=float)
            series = array[1:] / array[:-1] - 1
            if not np.isfinite(series).all():
                return {"status": "invalid_returns", "reason": f"Nonfinite return for {ticker}."}
            returns[ticker] = series
    if any(ticker in missing for ticker in tickers[:2]):
        return {"status": "missing_history", "missing_sessions": missing}
    stock, market_returns = returns[case.ticker], returns[market]
    market_model = _fit(market_returns[:, None], stock, (market,))
    raw = _statistics(market_returns, stock)
    raw["outside_fit_range"] = []
    models = {"raw_market_adjusted": raw}
    if market_model is not None:
        models["market_ols"] = market_model
    if sector in returns and sector not in {case.ticker, market}:
        sector_model = _fit(np.column_stack((market_returns, returns[sector])), stock, (market, sector))
        if sector_model is not None:
            models["market_sector_ols"] = sector_model
    peers_used = [ticker for ticker in peers if ticker in returns]
    if len(peers_used) >= 2:
        peer_basket = np.mean([returns[ticker] for ticker in peers_used], axis=0)
        peer_model = _fit(np.column_stack((market_returns, peer_basket)), stock, (market, "peer_basket"))
        if peer_model is not None:
            models["market_peer_ols"] = peer_model
    calibrated = {key: value for key, value in models.items() if key != "raw_market_adjusted"}
    chosen = min(models, key=lambda key: models[key]["selection_mae"])
    end_dates = [session.isoformat() for session in sessions[1:]]
    selection_end = FIT_DAYS + SELECTION_DAYS
    result = {
        "status": "compared", "ticker": case.ticker, "market": market,
        "sector_requested": sector, "sector_used": sector if "market_sector_ols" in models else None,
        "peers_requested": list(peers), "peers_used": peers_used if "market_peer_ols" in models else [],
        "event_window": [sessions[-2].isoformat(), sessions[-1].isoformat()],
        "fit_window": [end_dates[0], end_dates[FIT_DAYS - 1]], "fit_returns": FIT_DAYS,
        "selection_window": [end_dates[FIT_DAYS], end_dates[selection_end - 1]], "selection_returns": SELECTION_DAYS,
        "reference_window": [end_dates[selection_end], end_dates[-2]], "reference_returns": REFERENCE_DAYS,
        "event_stock_return": float(stock[-1]), "selected_model": chosen, "models": models,
        "ols_direction_agreement": (len({np.sign(model["abnormal_return"]) for model in calibrated.values()}) == 1
                                    if len(calibrated) > 1 else None),
        "missing_sessions": missing,
        "interpretation": "Historical relative performance conditional on proxy returns; no causal attribution or formal p-value.",
    }
    return result


def collect_event_history(case, client, sector=None, peers=()):
    sessions = _window(case)
    if not sessions:
        return {}, {}
    market = case.prices.benchmark_ticker or "SPY"
    tickers = [ticker for ticker in (case.ticker, market, sector, *peers) if ticker]
    history, failures = {}, {}
    for ticker in dict.fromkeys(tickers):
        try:
            values = daily_closes(client, ticker.replace(".", "-"), sessions[0], sessions[-1])
            history[ticker] = {session: values[session] for session in sessions if session in values}
        except httpx.HTTPStatusError as exc:
            failures[ticker] = f"HTTP {exc.response.status_code}"
        except (httpx.RequestError, ValueError, KeyError, TypeError, IndexError):
            failures[ticker] = "unavailable market history"
    return history, failures


def main():
    parser = argparse.ArgumentParser(description="Estimate and replay a pre-event calibrated one-session event study.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--case", type=Path, help="Prepared MAIA case JSON")
    source.add_argument("--replay", type=Path, help="Snapshot produced by a previous event study")
    parser.add_argument("--output", type=Path, required=True, help="Snapshot and results JSON")
    args = parser.parse_args()
    if args.replay:
        snapshot = json.loads(args.replay.read_text(encoding="utf-8-sig"))
        case = Case.model_validate(snapshot["case"])
        sector = snapshot["sector"]
        peers = snapshot.get("peers", [])
        history = {ticker: {date.fromisoformat(day): price for day, price in rows.items()}
                   for ticker, rows in snapshot["history"].items()}
        failures = snapshot["fetch_failures"]
    else:
        case = Case.model_validate_json(args.case.read_text(encoding="utf-8-sig"))
        sector, peers = PEER_GROUPS.get(case.ticker, (None, ()))
        with httpx.Client(timeout=15, follow_redirects=False) as client:
            history, failures = collect_event_history(case, client, sector, peers)
    result = evaluate_event(case, history, sector, peers)
    output = {
        "case": case.model_dump(mode="json"), "sector": sector, "peers": list(peers),
        "source": SOURCE, "fetch_failures": failures,
        "history": {ticker: {day.isoformat(): price for day, price in rows.items()} for ticker, rows in history.items()},
        "result": result,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"{case.ticker} {result['status']} · {args.output.resolve()}")


if __name__ == "__main__":
    main()
