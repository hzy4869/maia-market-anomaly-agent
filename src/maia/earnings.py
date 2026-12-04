"""Verify quoted quarterly earnings figures and compare compatible observations."""

import re
from decimal import Decimal
from typing import Literal

from pydantic import Field

from .models import Case, EarningsMetric, Evidence, Record


class EarningsFigure(Record):
    evidence_id: str
    side: Literal["estimate", "actual"]
    metric: EarningsMetric
    period_quote: str = Field(min_length=1, max_length=120)
    quote: str = Field(min_length=1, max_length=550)
    label: str = Field(min_length=1, max_length=100)
    amount: str = Field(min_length=1, max_length=50)
    table_header: str | None = Field(default=None, max_length=550)


class EarningsExtraction(Record):
    figures: list[EarningsFigure] = Field(default_factory=list, max_length=20)


_ORDINALS = {"first": 1, "second": 2, "third": 3, "fourth": 4}
_QUARTER = r"(?:(?:fiscal[ -]+)?(?:q([1-4])|([1-4])q|(first|second|third|fourth)[ -]+quarter))"
_YEAR = r"(?:fy\s*\d{2}(?!\d)|(?:fy\s*|fiscal(?:[ -]+year)?[ -]+)?20\d{2})"
_QUARTER_FIRST = re.compile(rf"\b{_QUARTER}(?:[ -]+of|[ -]+and(?=[ -]+fiscal[ -]))?[ -]*({_YEAR})\b", re.I)
_YEAR_FIRST = re.compile(rf"\b({_YEAR})[ -]+{_QUARTER}\b", re.I)
_NUMBER = r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
_MONEY = re.compile(
    rf"(?:[+-]\s*)?(?:US\s*\$|USD\s*|(?<![A-Za-z])\$)\s*{_NUMBER}"
    r"(?:\s*(?:billion|million|bn|mn|b|m)\b)?"
    rf"|(?<![\w.]){_NUMBER}\s+(?:US\s+)?cents\b", re.I,
)
_ESTIMATE = re.compile(r"\b(?:consensus|estimat\w*|expect\w*|forecast\w*|project\w*|predict\w*)\b", re.I)
_PAST_RESULT = re.compile(r"\b(?:reported|posted|came in|beat|exceeded|missed)\b", re.I)
_OTHER_PERIOD = re.compile(r"\b(?:full[- ](?:fiscal )?year|annual|twelve months|next quarter)\b", re.I)
_CONSOLIDATED_REVENUE = re.compile(r"\b(?:total (?:net )?|consolidated |quarterly |net )?(?:revenues?|sales)\b", re.I)
_SEGMENT = re.compile(r"\b(?:segment|data cent(?:er|re)|automotive|advertising|services|gaming|cloud)\b", re.I)
_EPS = re.compile(r"\b(?:eps|(?:earnings|net income|loss) per (?:\w+ )?share)\b", re.I)
_SCALE = {"b": Decimal("1e9"), "bn": Decimal("1e9"), "billion": Decimal("1e9"),
          "m": Decimal("1e6"), "mn": Decimal("1e6"), "million": Decimal("1e6")}
GUIDANCE_METRICS = ("capex", "operating_expenses", "gross_margin", "revenue_guidance")
_GUIDANCE_LABELS = {
    "capex": re.compile(r"\b(?:capital expenditures?|capital spending|capex)\b", re.I),
    "operating_expenses": re.compile(r"\b(?:(?:total |operating )expenses?|opex)\b", re.I),
    "gross_margin": re.compile(r"\bgross margins?\b", re.I),
    "revenue_guidance": _CONSOLIDATED_REVENUE,
}
_GUIDANCE_PERIOD = re.compile(r"\b(?:FY\s*|(?:fiscal year|full[- ]year)\s+)(20\d{2})\b", re.I)
_GUIDANCE = re.compile(r"\b(?:outlook|guidance|expect\w*|anticipat\w*|forecast\w*|project\w*|will)\b", re.I)
_PAST_GUIDANCE = re.compile(r"\b(?:prior|previous|earlier|old)\b", re.I)
_RANGE_SEPARATOR = r"\s*(?:[-–—]|to)\s*"
_MONEY_RANGE = re.compile(
    rf"(?:US\s*)?\$\s*({_NUMBER})(?:\s*(billion|million|bn|mn|b|m)\b)?"
    rf"(?:{_RANGE_SEPARATOR}\$?\s*({_NUMBER}))?\s*(billion|million|bn|mn|b|m)?\b"
    rf"(?:\s*,?\s*(?:plus or minus|±)\s*({_NUMBER})\s*%)?", re.I,
)
_PERCENT = re.compile(rf"({_NUMBER})\s*%(?:{_RANGE_SEPARATOR}({_NUMBER})\s*%)?"
                      rf"(?:\s*,?\s*(?:plus or minus|±)\s*({_NUMBER})\s*(?:basis points|bps)\b)?", re.I)
_PAIRED_MARGIN = re.compile(
    rf"\bGAAP and non[ -]?GAAP gross margins?\b[^\d%]{{0,65}}"
    rf"(?P<gaap>{_NUMBER}\s*%)\s+and\s+(?P<adjusted>{_NUMBER}\s*%),?\s+respectively"
    rf"(?:\s*,?\s*(?:plus or minus|±)\s*(?P<tolerance>{_NUMBER})\s*(?:basis points|bps)\b)?",
    re.I,
)


def _text(value):
    return " ".join(value.split())


def _periods(text):
    matches = _QUARTER_FIRST.findall(text) + [(*m[1:], m[0]) for m in _YEAR_FIRST.findall(text)]
    periods = set()
    for q, reversed_q, ordinal, label in matches:
        year = re.search(r"\d+", label)[0]
        if len(year) == 2:
            year = "20" + year
        periods.add(f"Q{q or reversed_q or _ORDINALS[ordinal.lower()]} {year}")
    return periods


def _resolve_reported_period(period_quote, quote, source, related):
    periods = _periods(period_quote)
    if not periods:
        quarter = re.fullmatch(_QUARTER, period_quote, re.I)
        if quarter is None or not re.search(rf"\b{re.escape(period_quote)}\b", quote, re.I):
            return None
        q, reversed_q, ordinal = quarter.groups()
        number = q or reversed_q or _ORDINALS[ordinal.lower()]
        # Keep this fallback within the quoted chunk or its publisher metadata.
        context = [marker for marker in (*quarter_markers(_text(source.title)),
                                         *quarter_markers(_text(source.text[:600])), *source.period_context)
                   if _periods(marker)]
        periods = {period for marker in context for period in _periods(marker)}
        if len(periods) != 1 or not next(iter(periods)).startswith(f"Q{number} "):
            return None
        return next(iter(periods)), source.id, context[0]

    if len(periods) != 1:
        return None
    anchors = [(item.id, marker) for item in related
               for marker in (*quarter_markers(_text(item.title)), *quarter_markers(_text(item.text)),
                              *item.period_context)
               if _periods(marker) == periods]
    if not anchors:
        return None
    period_evidence_id, exact_anchor = next((a for a in anchors if a[1] == period_quote), anchors[0])
    return next(iter(periods)), period_evidence_id, exact_anchor


def quarter_markers(text):
    return [match[0] for pattern in (_QUARTER_FIRST, _YEAR_FIRST) for match in pattern.finditer(text)]


def reported_period(case):
    for item in case.evidence:
        if item.kind == "filing" and item.published_at == case.event_at:
            markers = quarter_markers(item.text[:600])
            if markers:
                return next(iter(_periods(markers[0])), None)
    return None


def fiscal_markers(text):
    return quarter_markers(text) + _guidance_year_markers(text)


def _guidance_year_markers(text):
    return [match[0] for match in _GUIDANCE_PERIOD.finditer(text)]


def _forward_periods(text):
    periods = _periods(text)
    return periods or {f"FY {year}" for year in _GUIDANCE_PERIOD.findall(text)}


def _basis(label, metric):
    if metric == "revenue":
        return "consolidated" if _CONSOLIDATED_REVENUE.fullmatch(label) else None
    if not _EPS.search(label):
        return None
    accounting = ("adjusted" if re.search(r"\b(?:adjusted|non[ -]?GAAP)\b", label, re.I)
                  else "GAAP" if re.search(r"\bGAAP\b", label, re.I) else "unspecified")
    shares = ("diluted" if re.search(r"\bdiluted\b", label, re.I)
              else "basic" if re.search(r"\bbasic\b", label, re.I) else "unspecified")
    return f"{accounting}_{shares}"


def _table_value(figure, source, quote, period):
    header = _text(figure.table_header)
    if (not header or header not in source or source.index(header) >= source.index(quote)
            or "in millions" not in header.lower() or "$" not in header):
        return None
    columns = [next(iter(_periods(match.group())), None)
               for match in _QUARTER_FIRST.finditer(header)]
    if columns.count(period) != 1 or len(columns) < 2:
        return None
    # The quoted row starts with the metric label, then optional numbered footnotes.
    row = re.fullmatch(rf"{re.escape(_text(figure.label))}(?:\*)?(?:\s*\(\d+\))*"
                       rf"((?:\s+\$?\s*{_NUMBER}){{{len(columns)}}})"
                       r"(?:\s+(?:(?:Up|Down)\s+)?[+-]?\d+(?:\.\d+)?\s*%){0,2}", quote, re.I)
    if not row:
        return None
    values = re.findall(_NUMBER, row[1])
    selected = values[columns.index(period)]
    if selected != _text(figure.amount).lstrip("$").strip():
        return None
    scale = _SCALE["million"] if figure.metric == "revenue" else Decimal(1)
    return selected, scale


def _prose_value(figure, quote):
    # Use one explicit monetary value and decline ambiguous unsigned losses or foreign currency.
    if re.search(r"(?:\b(?:CAD|AUD|HKD|CNY|EUR|GBP|loss)\b|(?:CA|C|A|HK)\s*\$|[€£¥]|\(\s*\$)", quote, re.I):
        return None
    amounts = list(_MONEY.finditer(quote))
    if len(amounts) != 1 or amounts[0][0] != _text(figure.amount):
        return None
    amount = amounts[0][0]
    match = re.search(_NUMBER, amount)
    number = match[0]
    suffix = amount[match.end():].strip().lower()
    if amount.startswith("-") and not number.startswith("-"):
        number = "-" + number.lstrip("+")
    if figure.metric == "revenue":
        return (number, _SCALE[suffix]) if suffix in _SCALE else None
    if suffix == "cents" or suffix == "us cents":
        return number, Decimal("0.01")
    return (number, Decimal(1)) if not suffix else None


def _guidance_bounds(amount, metric):
    amount = _text(amount)
    if metric == "gross_margin":
        match = _PERCENT.fullmatch(amount)
        if not match:
            return None
        point, high, tolerance = match.groups()
        low = Decimal(point)
        if tolerance and high:
            return None
        if tolerance:
            spread = Decimal(tolerance) / 100
            return low - spread, low + spread
        return low, Decimal(high) if high else low
    match = _MONEY_RANGE.fullmatch(amount)
    if not match:
        return None
    low, low_scale, high, high_scale, tolerance = match.groups()
    if not (low_scale or high_scale) or (high and low_scale and not high_scale):
        return None
    scale = _SCALE[(low_scale or high_scale).lower()]
    lower = Decimal(low.replace(",", "")) * scale
    if tolerance:
        spread = Decimal(tolerance.replace(",", "")) / 100
        if high or not 0 <= spread <= 1:
            return None
        return lower - abs(lower) * spread, lower + abs(lower) * spread
    return lower, Decimal(high.replace(",", "")) * _SCALE[high_scale.lower()] if high else lower


def issuer_guidance_candidates(evidence, metric, period=None):
    """Recover the explicit current issuer range if a model fails to copy it verbatim."""
    candidates = []
    amount_pattern = _PERCENT if metric == "gross_margin" else _MONEY_RANGE
    for item in evidence:
        body = _text(item.text)
        for sentence in re.finditer(r".+?(?:\.(?=\s+[A-Z])|$)", body):
            text = sentence[0]
            label = _GUIDANCE_LABELS[metric].search(text)
            if label is None:
                continue
            amount = amount_pattern.search(text, label.end())
            if amount is None:
                continue
            triggers = list(_GUIDANCE.finditer(text[:amount.start()]))
            if not triggers:
                continue
            before_label = [trigger for trigger in triggers if trigger.start() < label.start()]
            start = before_label[-1].start() if before_label else label.start()
            if re.search(r"\b(?:not|never|cannot|no longer)\s*$", text[max(0, start - 25):start], re.I):
                continue
            paired = _PAIRED_MARGIN.search(text) if metric == "gross_margin" else None
            if paired:
                values = [paired["gaap"], paired["adjusted"]]
                quote = text[min(start, paired.start()):paired.end()].strip()
                metric_label = "GAAP and non-GAAP gross margins"
                if metric_label not in quote:
                    continue
            else:
                values = [amount[0].strip()]
                metric_label = label[0]
                if metric == "gross_margin":
                    basis = re.search(r"(?:non[ -]?GAAP|GAAP|adjusted)\s*$", text[:label.start()], re.I)
                    if basis:
                        start = min(start, basis.start())
                        metric_label = text[basis.start():label.end()]
                quote = text[start:amount.end()].strip()
            if len(quote) > 550 or _PAST_GUIDANCE.search(quote):
                continue
            offset = body.index(quote)
            periods = {period} if period else _forward_periods(quote) or _forward_periods(body[max(0, offset - 350):offset])
            if len(periods) != 1:
                continue
            period_quote = next(iter(periods))
            candidates.extend(EarningsFigure(evidence_id=item.id, side="actual", metric=metric,
                                             period_quote=period_quote, quote=quote, label=metric_label, amount=value)
                              for value in values)
            if period and len(candidates) >= 4:
                return candidates
    return candidates


def _verify_guidance(figure, source, body, quote, label):
    if not quote or not label or quote not in body or label not in quote or not _GUIDANCE_LABELS[figure.metric].search(label):
        return None, "unverified_metric_quote"
    if figure.metric == "revenue_guidance" and _SEGMENT.search(quote):
        return None, "unverified_metric_basis"
    periods = _forward_periods(_text(figure.period_quote))
    if len(periods) != 1:
        return None, "unverified_guidance_period"
    period = next(iter(periods))
    offset = body.index(quote)
    context = body[max(0, offset - 350):offset + len(quote)]
    period_sources = [context] if figure.side == "actual" else [context, source.title, *source.period_context]
    anchors = [anchor for text in period_sources for anchor in fiscal_markers(text)
               if _forward_periods(anchor) == {period}]
    displayed_periods = _forward_periods(quote)
    if not anchors or displayed_periods - {period}:
        return None, "unverified_guidance_period"
    if figure.side == "estimate":
        if (not _ESTIMATE.search(quote) or _PAST_RESULT.search(quote)
                or not re.search(r"\b(?:analysts?|consensus|wall street|visible alpha|lseg|factset)\b", quote, re.I)):
            return None, "unverified_estimate_label"
    elif not _GUIDANCE.search(quote) or _PAST_GUIDANCE.search(quote):
        return None, "not_current_issuer_guidance"
    amount = _text(figure.amount)
    pattern = _PERCENT if figure.metric == "gross_margin" else _MONEY_RANGE
    matches = [match[0].strip() for match in pattern.finditer(quote)]
    extended = body[offset:offset + len(quote) + 80]
    if any(match.start() < len(quote) < match.end() for match in pattern.finditer(extended)):
        return None, "incomplete_guidance_range"
    bounds = _guidance_bounds(amount, figure.metric)
    paired = _PAIRED_MARGIN.search(quote) if figure.metric == "gross_margin" and figure.side == "actual" else None
    paired_basis = None
    if paired and 2 == len(matches) and paired["gaap"] != paired["adjusted"]:
        paired_basis = next((basis for group, basis in (("gaap", "GAAP"), ("adjusted", "adjusted"))
                             if paired[group] == amount), None)
        if paired_basis and bounds and paired["tolerance"]:
            tolerance = Decimal(paired["tolerance"]) / 100
            bounds = bounds[0] - tolerance, bounds[1] + tolerance
    if (matches != [amount] and not paired_basis) or not bounds or bounds[0] > bounds[1]:
        return None, "unverified_value_or_unit"
    if figure.side == "estimate" and bounds[0] != bounds[1]:
        return None, "estimate_is_not_a_point"
    if figure.metric == "gross_margin":
        basis = paired_basis or ("adjusted" if re.search(r"\b(?:adjusted|non[ -]?GAAP)\b", label, re.I)
                                 else "GAAP" if re.search(r"\bGAAP\b", label, re.I) else "unspecified")
        unit = "percent"
    else:
        basis = "consolidated"
        if figure.metric == "operating_expenses":
            basis = "operating expenses" if re.search(r"\b(?:operating|opex)\b", label, re.I) else "total expenses"
        qualifier = re.search(r"\b(including|excluding)\b[^.,;]{1,90}", quote, re.I)
        if qualifier:
            basis += ": " + qualifier[0].casefold()
        unit = "USD"
    observation = {
        **figure.model_dump(), "period_quote": anchors[0], "period": period, "period_evidence_id": source.id,
        "basis": basis, "unit": unit, "low": format(bounds[0], "f"), "high": format(bounds[1], "f"),
        "published_at": source.published_at.isoformat(), "source": source.source, "url": source.url,
        "updated_at": source.updated_at.isoformat() if source.updated_at is not None else None,
    }
    if figure.side == "estimate":
        observation["estimate_type"] = "reported_consensus" if "consensus" in quote.lower() else "reported_estimate"
    return observation, None


def _verify(case, figure, sources):
    source = sources.get(figure.evidence_id)
    if source is None:
        return None, "unknown_evidence"
    if figure.side == "estimate":
        if source.kind not in {"news", "other"} or source.published_at >= case.event_at or (
            source.updated_at is not None and source.updated_at >= case.event_at
        ):
            return None, "estimate_not_available_before_release"
    elif source.kind != "filing" or not case.event_at <= source.published_at <= case.cutoff_at:
        return None, "actual_not_in_event_filing"
    quote = _text(figure.quote)
    label = _text(figure.label)
    body = _text(source.text)
    if figure.metric in GUIDANCE_METRICS:
        return _verify_guidance(figure, source, body, quote, label)
    period_quote = _text(figure.period_quote)
    related = [item for item in sources.values() if item.id == source.id or (
        source.kind == "filing" and source.url and item.url == source.url
        and item.published_at == source.published_at and item.kind == source.kind
    )]
    resolved = _resolve_reported_period(period_quote, quote, source, related)
    if resolved is None:
        return None, "unverified_fiscal_quarter"
    period, period_evidence_id, exact_anchor = resolved
    if (not quote or quote not in body or not label or _periods(quote) - {period}
            or _OTHER_PERIOD.search(quote) or not re.search(rf"(?<!\w){re.escape(label)}(?!\w)", quote)):
        return None, "unverified_metric_quote"
    basis = _basis(label, figure.metric)
    if not basis or (figure.metric == "revenue" and _SEGMENT.search(quote)):
        return None, "unverified_metric_basis"
    if figure.metric == "eps" and _basis(quote, "eps") != basis:
        return None, "unverified_metric_basis"
    if figure.side == "estimate" and (not _ESTIMATE.search(quote) or _PAST_RESULT.search(quote)):
        return None, "unverified_estimate_label"
    if figure.side == "actual" and _ESTIMATE.search(quote):
        return None, "forecast_in_actual_quote"
    parsed = (_table_value(figure, body, quote, period) if figure.table_header and figure.side == "actual"
              else _prose_value(figure, quote))
    if parsed is None:
        return None, "unverified_value_or_unit"
    number, scale = parsed
    value = Decimal(number.replace(",", ""))
    normalized_value = value * scale
    precision = Decimal(1).scaleb(value.as_tuple().exponent) * scale
    observation = {
        **figure.model_dump(), "period_quote": exact_anchor, "period": period,
        "period_evidence_id": period_evidence_id, "basis": basis,
        "unit": "USD" if figure.metric == "revenue" else "USD/share",
        "value": format(normalized_value, "f"), "precision": format(precision, "f"),
        "published_at": source.published_at.isoformat(), "source": source.source, "url": source.url,
        "updated_at": source.updated_at.isoformat() if source.updated_at is not None else None,
    }
    if figure.side == "estimate":
        observation["estimate_type"] = "reported_consensus" if "consensus" in quote.lower() else "reported_estimate"
    return observation, None


def compare_earnings(case: Case, evidence: list[Evidence], extraction: EarningsExtraction,
                     metrics=("revenue", "eps"), fiscal_period=None) -> dict:
    sources = {item.id: item for item in evidence}
    observations, rejected = [], []
    for figure in extraction.figures:
        if figure.metric not in metrics:
            continue
        observation, reason = _verify(case, figure, sources)
        if observation is not None and fiscal_period and observation["period"] != fiscal_period:
            observation, reason = None, "requested_period_mismatch"
        if observation is not None:
            if observation not in observations:
                observations.append(observation)
        else:
            rejected.append({"evidence_id": figure.evidence_id, "side": figure.side,
                             "metric": figure.metric, "reason": reason,
                             "period_quote": figure.period_quote, "amount": figure.amount})

    checks = []
    for metric in metrics:
        actuals = [row for row in observations if row["metric"] == metric and row["side"] == "actual"]
        estimates = [row for row in observations if row["metric"] == metric and row["side"] == "estimate"]
        if not (actuals and estimates):
            checks.append({"metric": metric, "status": "missing_data",
                           "missing": [side for side, rows in (("actual", actuals), ("estimate", estimates)) if not rows]})
            continue
        for estimate in estimates:
            same_period = [row for row in actuals if row["period"] == estimate["period"]]
            matches = [row for row in same_period if row["basis"] == estimate["basis"]
                       and row["unit"] == estimate["unit"] and "unspecified" not in row["basis"]]
            if not matches:
                checks.append({"metric": metric, "status": "basis_mismatch" if same_period else "period_mismatch",
                               "estimate": estimate, "actual_options": same_period or actuals})
                continue
            if metric in GUIDANCE_METRICS:
                ranges = {(row["low"], row["high"]) for row in matches}
                if len(ranges) != 1:
                    checks.append({"metric": metric, "status": "conflicting_actuals",
                                   "estimate": estimate, "actual_options": matches})
                    continue
                actual = matches[0]
                expected = Decimal(estimate["low"])
                low, high = Decimal(actual["low"]), Decimal(actual["high"])
                status = ("guidance_above_estimate" if low > expected else "guidance_below_estimate"
                          if high < expected else "estimate_inside_guidance")
                checks.append({"metric": metric, "status": status, "estimate": estimate, "actual": actual,
                               "low_minus_estimate": format(low - expected, "f"),
                               "high_minus_estimate": format(high - expected, "f"),
                               "difference_unit": "percentage points" if actual["unit"] == "percent" else "USD"})
                continue
            # Prefer the most precise issuer disclosure. Conflicting values at that precision block comparison.
            actual = min(matches, key=lambda row: Decimal(row["precision"]))
            actual_value = Decimal(actual["value"])
            if any(abs(Decimal(row["value"]) - actual_value) >
                   (Decimal(row["precision"]) + Decimal(actual["precision"])) / 2 for row in matches):
                checks.append({"metric": metric, "status": "conflicting_actuals",
                               "estimate": estimate, "actual_options": matches})
                continue
            expected_value = Decimal(estimate["value"])
            delta = actual_value - expected_value
            tolerance = (Decimal(actual["precision"]) + Decimal(estimate["precision"])) / 2
            status = ("in_line" if not delta else "within_reported_precision" if abs(delta) < tolerance
                      else "beat" if delta > 0 else "miss")
            checks.append({"metric": metric, "status": status, "estimate": estimate, "actual": actual,
                           "shortfall_evidence": {"miss": "supports", "beat": "weakens",
                                                  "in_line": "weakens"}.get(status, "unresolved"),
                           "difference": format(delta, "f"),
                           "difference_pct": format(delta / abs(expected_value) * 100, ".4f")
                           if expected_value else None})
    return {"checks": checks, "observations": observations, "rejected": rejected}
