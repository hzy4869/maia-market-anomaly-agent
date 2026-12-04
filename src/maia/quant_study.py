"""Run a point-in-time earnings-event cohort and compare evidence feature sets."""

import argparse
import json
import os
import sqlite3
from bisect import bisect_right
from collections import Counter
from contextlib import closing
from datetime import datetime, time, timedelta
from math import isclose, isfinite
from pathlib import Path
from statistics import mean
from threading import local

import httpx
import numpy as np
from dotenv import load_dotenv

from .discovery import EASTERN
from .models import Case
from .quant_data import StudySpec, collect, is_financial_release, sessions_between
from .quant_features import (AGENT_FEATURES, FINANCIAL_FEATURES, PRICE_FEATURES, archive_index, build_features,
                             case_key, investigate_case)
from .reasoning import DeepSeekReasoner


GROUPS = {"A": PRICE_FEATURES, "B": PRICE_FEATURES + FINANCIAL_FEATURES,
          "C": PRICE_FEATURES + FINANCIAL_FEATURES + AGENT_FEATURES}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as output:
        json.dump(value, output, ensure_ascii=False, indent=2, allow_nan=False)
        output.write("\n")


def _time(value):
    moment = datetime.fromisoformat(value)
    if moment.utcoffset() is None:
        raise ValueError("Event times must include a timezone")
    return moment


def checked_cases(collection, spec):
    if collection["version"] != 1:
        raise ValueError("Unknown collection version")
    collected_at = _time(collection["collected_at"])
    sessions = sessions_between(spec.start, spec.end, spec.holding_sessions)
    openings, closings = zip(*sessions)
    seen = set()
    for row in collection["events"]:
        case = Case.model_validate(row["case"])
        signal = _time(row["signal_at"])
        filing_date = case.event_at.astimezone(EASTERN).date()
        reaction_index = bisect_right(closings, case.event_at)
        original_filing = [e for e in case.evidence if e.kind == "filing" and e.published_at == case.event_at
                           and max(e.published_at, e.updated_at or e.published_at) <= case.cutoff_at]
        if (case.synthetic or case.case_id in seen or not spec.start <= filing_date <= spec.end
                or case.ticker not in spec.universe or spec.universe[case.ticker] != case.prices.benchmark_ticker
                or case.prices.stock_end / case.prices.stock_start - 1 > -spec.min_drop
                or not is_financial_release(original_filing)
                or not any(e.id in case.positive_evidence_ids and case.positive_claim in e.text for e in original_filing)
                or not 0 < reaction_index < len(closings)
                or (case.prices.start_at, case.prices.end_at) != tuple(closings[reaction_index - 1:reaction_index + 1])
                or case.cutoff_at != case.prices.end_at
                or case.cutoff_at + timedelta(minutes=spec.signal_delay_minutes) != signal):
            raise ValueError(f"Ineligible or repeated event {case.case_id}")
        seen.add(case.case_id)
        outcome = row["outcome"]
        if outcome:
            spread = outcome["stock_return"] - outcome["benchmark_return"]
            first = bisect_right(openings, signal)
            last = first + spec.holding_sessions - 1
            entry, exit_ = _time(outcome["entry_at"]), _time(outcome["exit_at"])
            if (last >= len(sessions) or (entry, exit_) != (openings[first], closings[last])
                    or not signal < entry < exit_ < collected_at
                    or not isfinite(spread) or not isclose(spread, outcome["relative_return"], abs_tol=1e-12)):
                raise ValueError(f"Invalid execution prices or chronology for {case.case_id}")
        yield case, row


def make_events(collection, archive, enrich=None, *, allow_retrospective=False):
    spec = StudySpec.model_validate(collection["spec"])
    cases = list(checked_cases(collection, spec))
    saved = archive_index(archive, [case for case, _ in cases]) if archive else {}
    events = []
    for case, row in cases:
        issues = []
        if enrich is None:
            inputs = saved.get(case_key(case), [])
        else:
            try:
                path, state = enrich(case)
                inputs = [(path, state, case)]
            except (httpx.HTTPError, ValueError, RuntimeError) as exc:
                issues.append({"reason": "investigation_failed", "error": type(exc).__name__})
                inputs = []
        features = build_features(case, inputs, signal_at=_time(row["signal_at"]),
                                  allow_retrospective=allow_retrospective)
        features["archive_issues"].extend(issues)
        events.append({"case_id": case.case_id, "ticker": case.ticker, "sector": case.prices.benchmark_ticker,
                       "filing_at": case.event_at.isoformat(), "evidence_cutoff": case.cutoff_at.isoformat(),
                       "signal_at": row["signal_at"], "positive_claim": case.positive_claim, "features": features,
                       "outcome": row["outcome"], "outcome_status": row["outcome_status"]})
    return spec, events


def store_database(path, collection, events):
    if path.exists():
        raise FileExistsError(path)
    event_records = {row["case"]["case_id"]: row["case"] for row in collection["events"]}
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.executescript("""
            CREATE TABLE study (key TEXT PRIMARY KEY, value_json TEXT NOT NULL);
            CREATE TABLE events (
                case_id TEXT PRIMARY KEY, ticker TEXT NOT NULL, sector TEXT NOT NULL,
                filing_at TEXT NOT NULL, evidence_cutoff TEXT NOT NULL, signal_at TEXT NOT NULL,
                case_json TEXT NOT NULL, features_json TEXT NOT NULL);
            CREATE INDEX events_filing ON events(filing_at, ticker);
            CREATE TABLE outcomes (
                case_id TEXT PRIMARY KEY REFERENCES events(case_id), status TEXT NOT NULL,
                outcome_json TEXT);
            CREATE TABLE coverage (ticker TEXT NOT NULL, status TEXT NOT NULL, record_json TEXT NOT NULL);
        """)
        connection.executemany("INSERT INTO study VALUES (?, ?)", [
            (key, json.dumps(value, ensure_ascii=False)) for key, value in collection.items()
            if key not in {"events", "coverage"}
        ])
        for row in events:
            id_ = row["case_id"]
            connection.execute("INSERT INTO events VALUES (?, ?, ?, ?, ?, ?, ?, ?)", (
                id_, row["ticker"], row["sector"], row["filing_at"], row["evidence_cutoff"], row["signal_at"],
                json.dumps(event_records[id_], ensure_ascii=False), json.dumps(row["features"], ensure_ascii=False),
            ))
            connection.execute("INSERT INTO outcomes VALUES (?, ?, ?)", (
                id_, row["outcome_status"], json.dumps(row["outcome"]) if row["outcome"] else None,
            ))
        connection.executemany("INSERT INTO coverage VALUES (?, ?, ?)", [
            (row["ticker"], row["status"], json.dumps(row, ensure_ascii=False)) for row in collection["coverage"]
        ])


def temporal_split(spec, events):
    boundary = datetime.combine(spec.holdout_from, time.min, EASTERN)
    train, holdout, purged = [], [], []
    for row in sorted(events, key=lambda e: (_time(e["signal_at"]), e["ticker"])):
        if _time(row["signal_at"]) >= boundary:
            holdout.append(row)
        elif row["outcome"] is not None:
            if _time(row["outcome"]["exit_at"]) < boundary:
                train.append(row)
            else:
                purged.append(row["case_id"])
    return train, holdout, purged


def fit_predict(train, holdout, columns):
    def design(rows):
        return np.asarray([[row["features"]["values"].get(name) for name in columns] for row in rows], dtype=float)

    training, testing = design(train), design(holdout)
    present = np.isfinite(training)
    # Completely unobserved columns cannot be learned. Future data never fills their means or scales.
    keep = present.any(axis=0)
    training, testing = training[:, keep], testing[:, keep]
    present = np.isfinite(training)
    centers = np.nansum(training, axis=0) / present.sum(axis=0)
    filled = np.where(present, training, centers)
    scales = np.std(filled, axis=0)
    scales = np.where(scales > 1e-10, scales, 1.)
    optional = ~present.all(axis=0)

    def encode(values):
        available = np.isfinite(values)
        scaled = (np.where(available, values, centers) - centers) / scales
        return np.column_stack((np.ones(len(values)), np.clip(scaled, -8., 8.), (~available)[:, optional]))

    x, test_x = encode(training), encode(testing)
    y = np.asarray([row["outcome"]["relative_return"] < 0 for row in train], dtype=float)
    weights = np.zeros(x.shape[1])
    penalty = np.eye(x.shape[1])
    penalty[0, 0] = 0

    def sigmoid(values):
        return 1 / (1 + np.exp(-np.clip(values, -30., 30.)))

    for _ in range(40):
        probability = sigmoid(x @ weights)
        variance = probability * (1 - probability)
        step = np.linalg.solve(x.T @ (variance[:, None] * x) + penalty,
                               x.T @ (probability - y) + penalty @ weights)
        weights -= step
        if np.max(np.abs(step)) < 1e-8:
            break
    return sigmoid(test_x @ weights).tolist(), [name for name, used in zip(columns, keep) if used]


def _metrics(probabilities, rows, cost):
    spreads = [row["outcome"]["relative_return"] for row in rows]
    labels = [spread < 0 for spread in spreads]
    positives = [p for p, label in zip(probabilities, labels) if label]
    negatives = [p for p, label in zip(probabilities, labels) if not label]
    gross = [-spread for p, spread in zip(probabilities, spreads) if p >= .5]
    net = [value - cost for value in gross]
    auc = (mean(float(p > n) + .5 * (p == n) for p in positives for n in negatives)
           if positives and negatives else None)
    return {"brier": mean((p - y) ** 2 for p, y in zip(probabilities, labels)), "auc": auc,
            "predicted_continuations": len(gross), "trade_coverage": len(gross) / len(rows),
            "mean_gross_selected": mean(gross) if gross else None,
            "mean_net_selected": mean(net) if net else None, "mean_net_per_event": sum(net) / len(rows),
            "profitable_signal_rate": mean(value > 0 for value in net) if net else None}


def _coverage(events):
    return {"events": len(events), "outcomes": sum(row["outcome"] is not None for row in events),
            "has_pre_event_estimate": sum(any(o["side"] == "estimate" for o in row["features"]["eligible_numeric_observations"])
                                          for row in events),
            "has_reported_consensus": sum(any(o.get("estimate_type") == "reported_consensus"
                                              for o in row["features"]["eligible_numeric_observations"]) for row in events),
            "has_verified_comparison": sum(bool(row["features"]["financial"]) for row in events),
            "has_agent_evaluation": sum(row["features"]["agent"] is not None for row in events),
            "non_missing": {name: sum(row["features"]["values"].get(name) is not None for row in events)
                            for name in GROUPS["C"]}}


def evaluate(spec, collection, events, *, allow_retrospective=False):
    train, holdout, purged = temporal_split(spec, events)
    score_positions = [index for index, row in enumerate(holdout) if row["outcome"] is not None]
    scored = [holdout[index] for index in score_positions]
    result = {"spec": spec.model_dump(mode="json"), "collected_at": collection["collected_at"],
              "selection_model": collection.get("selection_model"), "sample_type": "retrospective_pilot",
              "archive_timing": "retrospective_diagnostic" if allow_retrospective else "recorded_by_signal",
              "cohort_funnel": dict(Counter(row["status"] for row in collection["coverage"])),
              "outcome_funnel": dict(Counter(row["outcome_status"] for row in events)),
              "archive_timing_funnel": dict(Counter(issue["reason"] for row in events
                      for issue in row["features"].get("archive_issues", []) if issue["reason"].startswith("archive_"))),
              "coverage": {"all": _coverage(events), "train": _coverage(train), "holdout": _coverage(holdout)},
              "holdout_continuations": sum(row["outcome"]["relative_return"] < 0 for row in scored),
              "purged_cases": purged, "groups": {}, "predictions": []}
    if not holdout or len({row["outcome"]["relative_return"] < 0 for row in train}) < 2:
        result["status"] = "insufficient_sample"
        return result
    predictions = [{"case_id": row["case_id"], "ticker": row["ticker"], "signal_at": row["signal_at"],
                    "outcome_status": row["outcome_status"], **(row["outcome"] or {}), "probabilities": {}}
                   for row in holdout]
    cost = spec.round_trip_bps / 10_000
    for key, names in GROUPS.items():
        probabilities, fitted = fit_predict(train, holdout, names)
        for summary, value in zip(predictions, probabilities):
            summary["probabilities"][key] = value
        missing = sum(p >= .5 for row, p in zip(holdout, probabilities) if row["outcome"] is None)
        metrics = _metrics([probabilities[index] for index in score_positions], scored, cost) if scored else {}
        added = FINANCIAL_FEATURES if key == "B" else AGENT_FEATURES
        result["groups"][key] = {**metrics, "fit_columns": fitted, "unscored_signals": missing,
                                 "has_incremental_features": key == "A" or bool(set(fitted) & set(added))}
    result["status"] = "evaluated" if scored else "signals_only"
    result["predictions"] = predictions
    b, c = (result["groups"][group] for group in ("B", "C"))
    result["C_minus_B"] = {key: c[key] - b[key] if c.get(key) is not None and b.get(key) is not None else None
                          for key in ("brier", "auc", "mean_net_per_event", "trade_coverage")}
    return result


def render_report(result):
    spec = result["spec"]
    lines = ["# MAIA 财报事件量化研究", "",
             f"固定股票池 {len(spec['universe'])} 家，公告范围 {spec['start']} 至 {spec['end']}，"
             f"最低下跌幅度 {spec['min_drop']:.0%}。从 {spec['holdout_from']} 划出时间留出集。", "",
             "事件在反应收盘后确认。模拟从信号后的首个交易日开盘成交，在第 "
             f"{spec['holding_sessions']} 个持有交易日收盘退出。"
             f"单次事件空头加行业对冲的总往返成本设为 {spec['round_trip_bps']:g} bps。", "",
             ("档案证据按信号时间审计。只使用明确记录为信号前完成的调查结果。"
              if result["archive_timing"] == "recorded_by_signal" else
              "事后诊断模式。B/C 可使用后来生成的调查结果，其收益只能用来观察特征行为。"), "",
             "## 数据覆盖", "", "| 集合 | 事件 | 可计算后续收益 | 有公告前估计 | 有报道标注的共识 | 可核验预期差 | 有 Agent 审查 |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name, row in result["coverage"].items():
        values = tuple(row[key] for key in ("events", "outcomes", "has_pre_event_estimate", "has_reported_consensus",
                                            "has_verified_comparison", "has_agent_evaluation"))
        lines.append(f"| {name} | " + " | ".join(map(str, values)) + " |")
    lines.extend(["", "筛选状态计数", ""])
    lines.extend(f"- `{key}` {value}" for key, value in sorted(result["cohort_funnel"].items()))
    if result["status"] == "evaluated":
        lines.extend(["", "## 时间留出集", "",
                      f"留出样本 {result['coverage']['holdout']['events']} 起，"
                      f"可评分 {result['coverage']['holdout']['outcomes']} 起，其中 {result['holdout_continuations']} 起继续跑输行业。", "",
                      "| 组别 | Brier ↓ | AUC ↑ | 触发数 | 覆盖率 | 扣成本后每个入选事件 | 扣成本后每个样本事件 |",
                      "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"])

        def fmt(number, format_spec):
            return format(number, format_spec) if number is not None else "—"

        for key, row in result["groups"].items():
            cells = [key, fmt(row["brier"], ".3f"), fmt(row["auc"], ".3f"), str(row["predicted_continuations"]),
                     fmt(row["trade_coverage"], ".1%"), fmt(row["mean_net_selected"], ".2%"),
                     fmt(row["mean_net_per_event"], ".2%")]
            lines.append("| " + " | ".join(cells) + " |")
        lines.extend(["", "A 使用行情。B 加入财务预期差。C 再加入通过审查的市场解读和电话会特征。三组使用同一批事件。",
                      "概率大于等于 0.5 时计入事件级模拟。无信号事件在全样本收益指标中计为零。"])
        for key in ("B", "C"):
            row = result["groups"][key]
            if not row["has_incremental_features"]:
                lines.append(f"{key} 组在训练期缺少可用的新增特征。该组指标沿用较基础的特征配置。")
        if result["coverage"]["holdout"]["outcomes"] < result["coverage"]["holdout"]["events"]:
            lines.append("信号在全部留出事件上生成。收益和评分只使用结果已知的事件。未评分的触发数见 JSON。")
    elif result["status"] == "signals_only":
        lines.extend(["", "留出事件已生成信号，未来收益尚无可评分记录。"])
    else:
        lines.extend(["", "训练样本缺少双类别，或留出集没有事件。此次保留覆盖率和事件记录。"])
    if result["archive_timing_funnel"]:
        lines.extend(["", "档案时间审计计数", ""])
        lines.extend(f"- `{key}` {value}" for key, value in sorted(result["archive_timing_funnel"].items()))
    lines.extend(["", "历史资料为事后重建。公开时间和更新时间可以核对，实时可获得性和真实成交需要前向模拟验证。",
                  "费用和收益在事件级计算，事件可能重叠。借券可得性、冲击成本和组合资金约束未建模。", ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    scan = commands.add_parser("collect", help="Screen a fixed universe and freeze its price and SEC inputs")
    scan.add_argument("--spec", type=Path, required=True)
    scan.add_argument("--output", type=Path, required=True)
    scan.add_argument("--workers", type=int, choices=range(1, 7), default=1,
                      help="Concurrent disclosure assessments; SEC requests remain serialized")
    study = commands.add_parser("backtest", help="Build an event database and evaluate A/B/C on the time holdout")
    study.add_argument("--collection", type=Path, required=True)
    enrichment = study.add_mutually_exclusive_group()
    enrichment.add_argument("--archive-runs", type=Path, help="Use prior case-matched MAIA run records")
    enrichment.add_argument("--enrich", action="store_true", help="Run one fixed follow-up round for every screened event")
    study.add_argument("--allow-retrospective-features", action="store_true",
                       help="Diagnostic only: allow investigation results reconstructed after historical signals")
    study.add_argument("--output", type=Path, required=True, help="New result directory")
    args = parser.parse_args()

    try:
        if args.command == "collect":
            if args.output.exists():
                raise FileExistsError(args.output)
            load_dotenv()
            spec = StudySpec.model_validate(read_json(args.spec))
            reasoner = DeepSeekReasoner()
            reasoner.progressive_discovery = True
            thread = local()

            def assess(ticker, evidence):
                if not hasattr(thread, "reasoner"):
                    thread.reasoner = DeepSeekReasoner()
                    thread.reasoner.progressive_discovery = True
                return thread.reasoner.assess_disclosure(ticker, evidence)

            def progress(row):
                if row["stage"] == "filing_list" or row["status"] in {"eligible", "source_error"}:
                    print(f"{row['ticker']} {row.get('accession', row['stage'])} {row['status']}", flush=True)

            with httpx.Client(timeout=20, follow_redirects=False) as client:
                snapshot = collect(spec, client, assess if args.workers > 1 else reasoner.assess_disclosure,
                                   on_event=progress, assessment_workers=args.workers)
            write_json(args.output, {**snapshot, "selection_model": reasoner.model})
        else:
            if args.archive_runs is not None and not args.archive_runs.is_dir():
                raise ValueError("Archive run directory does not exist")
            if args.enrich and not args.allow_retrospective_features:
                raise ValueError("Historical --enrich requires --allow-retrospective-features")
            collection = read_json(args.collection)
            args.output.mkdir(parents=True, exist_ok=False)
            if args.enrich:
                load_dotenv()
                reasoner = DeepSeekReasoner()
                with httpx.Client(timeout=15, follow_redirects=False) as client:
                    def enrich(case):
                        print(f"Investigating {case.case_id}", flush=True)
                        state = investigate_case(case, client, reasoner, os.environ["DEEPSEEK_API_KEY"].strip(),
                                                 os.getenv("FMP_API_KEY", "").strip())
                        path = args.output / "signals" / case.case_id / "state.json"
                        write_json(path, state)
                        return path, state

                    spec, events = make_events(collection, None, enrich, allow_retrospective=True)
            else:
                spec, events = make_events(collection, args.archive_runs,
                                          allow_retrospective=args.allow_retrospective_features)
            report = evaluate(spec, collection, events, allow_retrospective=args.allow_retrospective_features)
            store_database(args.output / "events.sqlite3", {**collection, "archive_timing": report["archive_timing"]}, events)
            write_json(args.output / "results.json", report)
            (args.output / "report.md").write_text(render_report(report), encoding="utf-8")
        print(args.output.resolve())
    except (OSError, ValueError, RuntimeError, httpx.HTTPError) as exc:
        parser.exit(1, f"Study failed ({type(exc).__name__}): {str(exc)[:300]}\n")


if __name__ == "__main__":
    main()
