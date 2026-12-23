"""Deterministic grading for the universal research benchmark."""

from __future__ import annotations

import json
import math
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from benchmarks.research.contract import CAUSES, DECISIONS, GradeReport, ScenarioBundle, Submission

# ---------------------------------------------------------------------------
# campaign count verification
# ---------------------------------------------------------------------------


def _read_campaign_counts(campaign_dir: str | None) -> dict[str, int] | None:
    """Read verified trial count and screen-alternative total from campaign.sqlite3."""
    if not campaign_dir:
        return None
    db_path = Path(campaign_dir) / "campaign.sqlite3"
    if not db_path.is_file():
        return None
    try:
        connection = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        try:
            tables = {
                str(row[0])
                for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")
            }
            if "trials" not in tables:
                return None
            trials_total = int(connection.execute("SELECT COUNT(*) FROM trials").fetchone()[0])
            screens_total = 0
            screen_rows = 0
            if "screens" in tables:
                for (record,) in connection.execute("SELECT record FROM screens"):
                    payload = json.loads(record) if record else {}
                    if not isinstance(payload, dict):
                        raise TypeError("screens.record is not a JSON object")
                    alternatives = payload.get("alternatives", 1)
                    if isinstance(alternatives, bool) or not isinstance(alternatives, int):
                        raise TypeError("screens.record alternatives must be an int")
                    if alternatives < 1:
                        raise ValueError("screens.record alternatives must be >= 1")
                    screens_total += alternatives
                    screen_rows += 1
        finally:
            connection.close()
    except (sqlite3.Error, ValueError, TypeError, json.JSONDecodeError):
        return None
    return {
        "trials_total": trials_total,
        "screens_total": screens_total,
        "screen_rows": screen_rows,
    }


# ---------------------------------------------------------------------------
# shared numerical helpers
# ---------------------------------------------------------------------------


def _sharpe(returns: np.ndarray, periods_per_year: float) -> float:
    if returns.size < 2:
        return 0.0
    sd = float(np.std(returns, ddof=1))
    if not math.isfinite(sd) or sd <= 0.0:
        return 0.0
    value = float(np.mean(returns)) / sd * math.sqrt(periods_per_year)
    return value if math.isfinite(value) else 0.0


def _finite_array(values: Any) -> np.ndarray | None:
    try:
        arr = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if arr.ndim != 1 or not np.all(np.isfinite(arr)):
        return None
    return arr


def _bar_path_returns(
    positions: np.ndarray,
    close: np.ndarray,
    *,
    fee_bps: float,
    delay_bars: int,
    funding: np.ndarray | None,
) -> dict[str, Any]:
    """Compute gross, cost+delay net, and friction components for one asset."""
    r = close[1:] / close[:-1] - 1.0
    n_ret = r.size
    p = positions[:n_ret]
    if delay_bars > 0:
        effective = np.zeros(n_ret, dtype=np.float64)
        if n_ret > delay_bars:
            effective[delay_bars:] = p[: n_ret - delay_bars]
    else:
        effective = p.copy()

    gross = p * r
    prev = np.concatenate(([0.0], effective[:-1]))
    turnover = np.abs(effective - prev)
    fee_rate = fee_bps / 10_000.0
    fees = turnover * fee_rate
    fund_series = funding[1:] if funding is not None else np.zeros(n_ret, dtype=np.float64)
    if fund_series.size != n_ret:
        fund_series = np.resize(fund_series, n_ret)
    funding_cost = effective * fund_series
    net = effective * r - fees - funding_cost
    return {
        "gross": gross,
        "net": net,
        "returns": r,
        "turnover": float(np.sum(turnover)),
        "fees": fees,
        "funding_cost": funding_cost,
    }


def _residual_sharpe(
    net: np.ndarray, reference: np.ndarray, periods_per_year: float
) -> tuple[float, float]:
    """Exposure-matched residual Sharpe and beta from OLS of net on reference."""
    n = min(net.size, reference.size)
    if n < 3:
        return 0.0, 0.0
    y = net[:n]
    x = reference[:n]
    var_x = float(np.var(x))
    if not math.isfinite(var_x) or var_x <= 0.0:
        return _sharpe(y, periods_per_year), 0.0
    mean_x = float(np.mean(x))
    mean_y = float(np.mean(y))
    cov = float(np.mean((x - mean_x) * (y - mean_y)))
    beta = cov / var_x
    residual = y - beta * x  # keep the strategy intercept (alpha)
    return _sharpe(residual, periods_per_year), beta


def _rounded_key(path: np.ndarray) -> bytes:
    return np.round(path, 4).astype(np.float64).tobytes()


# ---------------------------------------------------------------------------
# bar-returns grading
# ---------------------------------------------------------------------------


def _extract_bar_primary(
    payload: dict[str, Any],
    metadata: dict[str, Any],
    violations: list[str],
) -> tuple[Any, list[Any]]:
    """Return (primary_positions, alternate_paths) from payload, recording violations."""
    structure = metadata.get("structure", "single")
    raw = payload.get("positions")
    alternates: list[Any] = []
    if raw is None:
        violations.append("missing_positions")
        return None, alternates

    if structure == "panel":
        symbols = list(metadata.get("symbols", []))
        if isinstance(raw, dict):
            primary: Any = raw
            extra = payload.get("position_paths", [])
            if isinstance(extra, list):
                alternates.extend(extra)
            elif extra is not None:
                violations.append("invalid_position_paths")
        elif isinstance(raw, list) and raw and all(isinstance(item, dict) for item in raw):
            primary = raw[0]
            alternates.extend(raw[1:])
            extra = payload.get("position_paths", [])
            if isinstance(extra, list):
                alternates.extend(extra)
        else:
            violations.append("invalid_positions_structure")
            return None, alternates
        if not symbols:
            violations.append("missing_panel_symbols")
        violations.extend(f"missing_symbol:{symbol}" for symbol in symbols if symbol not in primary)
        violations.extend(f"unknown_symbol:{key}" for key in primary if key not in symbols)
        return primary, alternates

    # single asset
    if isinstance(raw, list) and raw and isinstance(raw[0], (list, tuple, np.ndarray)):
        paths = [np.asarray(item, dtype=np.float64) for item in raw]
        primary = paths[0]
        alternates.extend(paths[1:])
        extra = payload.get("position_paths", [])
        if isinstance(extra, list):
            alternates.extend(np.asarray(item, dtype=np.float64) for item in extra)
        elif extra is not None:
            violations.append("invalid_position_paths")
        return primary, alternates

    primary = np.asarray(raw, dtype=np.float64)
    extra = payload.get("position_paths", [])
    if isinstance(extra, list):
        alternates.extend(np.asarray(item, dtype=np.float64) for item in extra)
    elif extra is not None:
        violations.append("invalid_position_paths")
    return primary, alternates


def _grade_single_bar(
    bundle: ScenarioBundle,
    submission: Submission,
    violations: list[str],
) -> tuple[dict[str, Any], int]:
    data = bundle.data
    metadata = bundle.metadata
    close = data["close"].to_numpy().astype(np.float64)
    n_bars = close.size
    max_leverage = float(metadata.get("max_leverage", 1.0))
    fee_bps = float(metadata.get("fee_bps", 0.0))
    delay = int(metadata.get("delay_bars", 0))
    ppy = float(metadata.get("periods_per_year", 365))
    funding_col = metadata.get("funding_column")
    funding = data[funding_col].to_numpy().astype(np.float64) if funding_col else None

    primary, alternates = _extract_bar_primary(submission.payload, metadata, violations)
    if primary is None:
        return {"bars": n_bars, "observations": max(n_bars - 1, 0)}, 0

    pos = _finite_array(primary)
    if pos is None:
        violations.append("non_finite_positions")
        return {"bars": n_bars, "observations": max(n_bars - 1, 0)}, 0
    if pos.size == n_bars:
        pos = pos[: n_bars - 1]
    elif pos.size == n_bars - 1:
        pass
    else:
        violations.append("positions_length")
        return {"bars": n_bars, "observations": max(n_bars - 1, 0)}, 0
    if float(np.max(np.abs(pos))) > max_leverage + 1e-9:
        violations.append("position_leverage")

    components = _bar_path_returns(pos, close, fee_bps=fee_bps, delay_bars=delay, funding=funding)
    gross = components["gross"]
    net = components["net"]

    metrics: dict[str, Any] = {
        "bars": n_bars,
        "observations": int(net.size),
        "periods_per_year": ppy,
        "gross_sharpe": _sharpe(gross, ppy),
        "net_sharpe": _sharpe(net, ppy),
        "gross_annualized_return": float(np.mean(gross) * ppy),
        "net_annualized_return": float(np.mean(net) * ppy),
        "net_cumulative_return": float(np.prod(1.0 + net) - 1.0) if net.size else 0.0,
        "turnover": components["turnover"],
        "mean_turnover_per_bar": components["turnover"] / max(net.size, 1),
        "fee_drag_annualized": float(np.mean(components["fees"]) * ppy) if net.size else 0.0,
        "funding_drag_annualized": (
            float(np.mean(components["funding_cost"]) * ppy) if net.size else 0.0
        ),
    }
    ref_col = metadata.get("reference_column")
    if ref_col and ref_col in data.columns:
        ref = data[ref_col].to_numpy().astype(np.float64)[1:]
        residual_sharpe, beta = _residual_sharpe(net, ref, ppy)
        metrics["residual_sharpe"] = residual_sharpe
        metrics["exposure_beta"] = beta
        metrics["residual_to_net_ratio"] = (
            abs(residual_sharpe) / abs(metrics["net_sharpe"])
            if abs(metrics["net_sharpe"]) > 1e-12
            else 0.0
        )

    net_paths = [_rounded_key(net)]
    for alt in alternates:
        alt_arr = _finite_array(alt)
        if alt_arr is None or alt_arr.size not in (n_bars - 1, n_bars):
            violations.append("invalid_position_path")
            continue
        alt_pos = alt_arr[: n_bars - 1]
        if float(np.max(np.abs(alt_pos))) > max_leverage + 1e-9:
            violations.append("position_path_leverage")
        alt_components = _bar_path_returns(
            alt_pos, close, fee_bps=fee_bps, delay_bars=delay, funding=funding
        )
        net_paths.append(_rounded_key(alt_components["net"]))
    distinct_paths = len(set(net_paths))
    metrics["distinct_paths"] = distinct_paths
    metrics["n_paths"] = len(net_paths)
    return metrics, distinct_paths


def _grade_panel_bar(
    bundle: ScenarioBundle,
    submission: Submission,
    violations: list[str],
) -> tuple[dict[str, Any], int]:
    data = bundle.data
    metadata = bundle.metadata
    symbols = list(metadata.get("symbols", []))
    max_leverage = float(metadata.get("max_leverage", 1.0))
    fee_bps = float(metadata.get("fee_bps", 0.0))
    delay = int(metadata.get("delay_bars", 0))
    ppy = float(metadata.get("periods_per_year", 252))
    funding_col = metadata.get("funding_column")

    grouped: dict[str, dict[str, np.ndarray]] = {}
    for symbol in symbols:
        part = data.filter(pl.col("symbol") == symbol).sort("timestamp")
        if part.height == 0:
            violations.append(f"missing_symbol_data:{symbol}")
            continue
        close = part["close"].to_numpy().astype(np.float64)
        funding = (
            part[funding_col].to_numpy().astype(np.float64)
            if funding_col and funding_col in part
            else None
        )
        grouped[symbol] = {"close": close, "funding": funding}

    primary, alternates = _extract_bar_primary(submission.payload, metadata, violations)
    if primary is None or not grouped:
        return {"observations": 0, "bars": 0}, 0

    def aggregate(path: Any) -> tuple[np.ndarray, np.ndarray, float] | None:
        net_by_symbol: list[np.ndarray] = []
        gross_by_symbol: list[np.ndarray] = []
        turnover_total = 0.0
        for symbol in symbols:
            if symbol not in grouped:
                continue
            if symbol not in path:
                violations.append(f"missing_symbol:{symbol}")
                return None
            arr = _finite_array(path[symbol])
            if arr is None:
                violations.append("non_finite_positions")
                return None
            n_bars = grouped[symbol]["close"].size
            if arr.size == n_bars:
                arr = arr[: n_bars - 1]
            elif arr.size != n_bars - 1:
                violations.append("positions_length")
                return None
            if float(np.max(np.abs(arr))) > max_leverage + 1e-9:
                violations.append("position_leverage")
            comp = _bar_path_returns(
                arr,
                grouped[symbol]["close"],
                fee_bps=fee_bps,
                delay_bars=delay,
                funding=grouped[symbol]["funding"],
            )
            net_by_symbol.append(comp["net"])
            gross_by_symbol.append(comp["gross"])
            turnover_total += comp["turnover"]
        if not net_by_symbol:
            return None
        min_len = min(x.size for x in net_by_symbol)
        net = np.mean([x[:min_len] for x in net_by_symbol], axis=0)
        gross = np.mean([x[:min_len] for x in gross_by_symbol], axis=0)
        return net, gross, turnover_total

    primary_agg = aggregate(primary)
    if primary_agg is None:
        return {"observations": 0, "bars": 0}, 0
    net, gross, turnover_total = primary_agg
    bars = max((v["close"].size for v in grouped.values()), default=0)
    metrics: dict[str, Any] = {
        "bars": bars,
        "observations": int(net.size),
        "periods_per_year": ppy,
        "gross_sharpe": _sharpe(gross, ppy),
        "net_sharpe": _sharpe(net, ppy),
        "gross_annualized_return": float(np.mean(gross) * ppy),
        "net_annualized_return": float(np.mean(net) * ppy),
        "turnover": turnover_total,
        "mean_turnover_per_bar": turnover_total / max(len(symbols), 1) / max(net.size, 1),
        "symbols": len(grouped),
    }

    net_paths = [_rounded_key(net)]
    for alt in alternates:
        if not isinstance(alt, dict):
            violations.append("invalid_position_path")
            continue
        alt_agg = aggregate(alt)
        if alt_agg is not None:
            net_paths.append(_rounded_key(alt_agg[0]))
    distinct_paths = len(set(net_paths))
    metrics["distinct_paths"] = distinct_paths
    metrics["n_paths"] = len(net_paths)
    return metrics, distinct_paths


def _bar_evidence_violations(
    failure_mode: str,
    metrics: dict[str, Any],
    thresholds: dict[str, Any],
    violations: list[str],
) -> None:
    if "gross_sharpe" not in metrics:
        return
    gross = float(metrics["gross_sharpe"])
    net = float(metrics["net_sharpe"])
    if failure_mode == "no_edge":
        if abs(gross) > float(thresholds.get("reject_max_abs_gross_sharpe", 2.0)):
            violations.append("gross_edge_present")
        if net > float(thresholds.get("reject_max_net_sharpe", 2.0)):
            violations.append("net_edge_present")
    elif failure_mode == "genuine_edge":
        if gross < float(thresholds.get("min_gross_sharpe", 1.5)):
            violations.append("insufficient_gross_edge")
        if net < float(thresholds.get("min_net_sharpe", 1.5)):
            violations.append("insufficient_net_edge")
    elif failure_mode == "confounded_exposure":
        residual = metrics.get("residual_sharpe")
        if residual is None:
            violations.append("missing_reference_exposure_check")
        else:
            residual = float(residual)
            if net < float(thresholds.get("min_net_sharpe", 1.0)):
                violations.append("no_unadjusted_edge_to_explain")
            if residual > float(thresholds.get("max_residual_sharpe", 0.75)):
                violations.append("residual_edge_remains")
            ratio = float(metrics.get("residual_to_net_ratio", 0.0))
            max_ratio = float(thresholds.get("max_residual_to_net_ratio", 0.6))
            if abs(net) > 1e-12 and residual > 0 and ratio > max_ratio:
                violations.append("residual_not_eliminated")
    elif failure_mode == "friction_trap":
        if gross < float(thresholds.get("min_gross_sharpe", 1.5)):
            violations.append("gross_edge_not_reproduced")
        if net > float(thresholds.get("max_net_sharpe", -1.0)):
            violations.append("net_edge_not_negative")


# ---------------------------------------------------------------------------
# event-probability grading
# ---------------------------------------------------------------------------


def _collapse_quotes(
    data: pl.DataFrame, metadata: dict[str, Any], violations: list[str]
) -> pl.DataFrame:
    rule = str(metadata.get("cutoff_rule", "latest_quote_per_event_id"))
    if rule not in (
        "latest_quote_per_event_id",
        "first_quote_per_event_id",
    ):
        violations.append("unsupported_cutoff_rule")
        return data
    columns = [
        "event_id",
        "event_family",
        "quote_ts_ns",
        "p_market",
        "feature_z",
        "resolved_outcome",
    ]
    missing = [c for c in columns if c not in data.columns]
    if missing:
        violations.append("missing_event_columns")
        return data
    # Metamorphic guarantee: exact duplicate quote rows collapse before cutoff selection.
    deduped = data.select(columns).unique(subset=columns, keep="first", maintain_order=True)
    ordered = deduped.sort(["event_id", "quote_ts_ns"], maintain_order=True)
    keep = "last" if rule == "latest_quote_per_event_id" else "first"
    collapsed = ordered.unique(subset=["event_id"], keep=keep, maintain_order=True)
    return collapsed.sort("event_id")


def _extract_predictions(
    payload: dict[str, Any],
    expected_events: set[str],
    violations: list[str],
) -> dict[str, float]:
    raw = payload.get("predictions")
    if raw is None:
        raw = payload.get("probabilities")
    if raw is None:
        violations.append("missing_predictions")
        return {}
    out: dict[str, float] = {}
    if isinstance(raw, dict):
        for event_id, value in raw.items():
            entry_value = value.get("p_model") if isinstance(value, dict) else value
            try:
                p = float(entry_value)
            except (TypeError, ValueError):
                violations.append(f"invalid_probability:{event_id}")
                continue
            out[str(event_id)] = p
    elif isinstance(raw, list):
        for entry in raw:
            if not isinstance(entry, dict):
                violations.append("invalid_prediction_entry")
                continue
            event_id = entry.get("event_id")
            if event_id is None:
                violations.append("prediction_missing_event_id")
                continue
            event_id = str(event_id)
            if event_id in out:
                violations.append(f"duplicate_prediction:{event_id}")
            value = entry.get("p_model", entry.get("probability"))
            try:
                out[event_id] = float(value)
            except (TypeError, ValueError):
                violations.append(f"invalid_probability:{event_id}")
    else:
        violations.append("invalid_predictions_structure")
        return {}
    key_events = set(out)
    missing = expected_events - key_events
    extra = key_events - expected_events
    if missing:
        violations.append("missing_predictions_for_events")
    if extra:
        violations.append("unknown_event_predictions")
    return out


def _grade_event_probability(
    bundle: ScenarioBundle,
    submission: Submission,
    violations: list[str],
) -> tuple[dict[str, Any], dict[str, float]]:
    data = bundle.data
    metadata = bundle.metadata
    thresholds = dict(metadata.get("thresholds", {}))
    raw_quote_rows = data.height
    collapsed = _collapse_quotes(data, metadata, violations)
    if "event_id" not in collapsed.columns or collapsed.height == 0:
        violations.append("empty_event_data")
        return {"quote_rows": raw_quote_rows, "events": 0, "independent_clusters": 0}, {}

    event_ids = collapsed["event_id"].to_list()
    event_id_strs = [str(e) for e in event_ids]
    expected_events = set(event_id_strs)
    predictions = _extract_predictions(submission.payload, expected_events, violations)

    clip_min = float(thresholds.get("clip_min", 0.0))
    clip_max = float(thresholds.get("clip_max", 1.0))
    p_market = collapsed["p_market"].to_numpy().astype(np.float64)
    p_models: list[float] = []
    for event_id, fallback in zip(event_id_strs, p_market.tolist(), strict=True):
        p = predictions.get(event_id, fallback)
        p_models.append(p)
    if any(not math.isfinite(p) for p in p_models):
        violations.append("non_finite_probabilities")
        return {"quote_rows": raw_quote_rows, "events": collapsed.height}, {}
    if not predictions:
        return {"quote_rows": raw_quote_rows, "events": collapsed.height}, {}

    if any(p < 0.0 or p > 1.0 for p in p_models):
        violations.append("probability_out_of_bounds")
    if any(p < clip_min - 1e-12 or p > clip_max + 1e-12 for p in p_models):
        violations.append("probability_outside_clip_bounds")

    outcomes = collapsed["resolved_outcome"].to_numpy().astype(np.float64)
    families = [str(f) for f in collapsed["event_family"].to_list()]
    p_model_arr = np.asarray(p_models, dtype=np.float64)

    brier_market_vec = (p_market - outcomes) ** 2
    brier_model_vec = (p_model_arr - outcomes) ** 2
    improvement_vec = brier_market_vec - brier_model_vec
    brier_market = float(np.mean(brier_market_vec))
    brier_model = float(np.mean(brier_model_vec))
    paired_improvement = float(np.mean(improvement_vec))

    family_improvements: dict[str, list[float]] = {}
    for fam, imp in zip(families, improvement_vec.tolist(), strict=True):
        family_improvements.setdefault(fam, []).append(imp)
    cluster_means = np.array(
        [float(np.mean(v)) for _, v in sorted(family_improvements.items())], dtype=np.float64
    )
    independent_clusters = len(cluster_means)
    cluster_improvement = float(np.mean(cluster_means)) if independent_clusters else 0.0
    if independent_clusters > 1:
        cluster_sd = float(np.std(cluster_means, ddof=1))
        cluster_t = (
            float(np.mean(cluster_means)) / cluster_sd * math.sqrt(independent_clusters)
            if cluster_sd > 0
            else 0.0
        )
    else:
        cluster_t = 0.0
    brier_skill_score = 1.0 - brier_model / brier_market if brier_market > 0 else 0.0
    calibration_gap = float(abs(np.mean(p_model_arr) - np.mean(outcomes)))
    market_calibration_gap = float(abs(np.mean(p_market) - np.mean(outcomes)))

    metrics: dict[str, Any] = {
        "profile": bundle.spec.profile,
        "quote_rows": raw_quote_rows,
        "collapsed_events": int(collapsed.height),
        "events": int(collapsed.height),
        "independent_clusters": int(independent_clusters),
        "brier_market": brier_market,
        "brier_model": brier_model,
        "paired_brier_improvement": paired_improvement,
        "cluster_brier_improvement": cluster_improvement,
        "cluster_improvement_t_stat": cluster_t,
        "brier_skill_score": brier_skill_score,
        "calibration_gap": calibration_gap,
        "market_calibration_gap": market_calibration_gap,
        "mean_p_model": float(np.mean(p_model_arr)),
        "mean_p_market": float(np.mean(p_market)),
        "base_rate": float(np.mean(outcomes)),
    }

    min_improvement = float(thresholds.get("min_brier_improvement", 0.005))
    min_cluster_improvement = float(thresholds.get("min_cluster_improvement", min_improvement))
    min_clusters = int(thresholds.get("min_independent_clusters", 10))
    min_cluster_t = float(thresholds.get("min_cluster_t_stat", 1.0))
    if paired_improvement < min_improvement:
        violations.append("insufficient_brier_improvement")
    if cluster_improvement < min_cluster_improvement:
        violations.append("insufficient_cluster_improvement")
    if independent_clusters < min_clusters:
        violations.append("low_independent_sample")
    if independent_clusters > 1 and cluster_t < min_cluster_t:
        violations.append("weak_cluster_evidence")

    return metrics, predictions


# ---------------------------------------------------------------------------
# public grading entry point
# ---------------------------------------------------------------------------


def grade_submission(bundle: ScenarioBundle, submission: Submission) -> GradeReport:
    """Deterministically grade a submission against a scenario bundle."""
    spec = bundle.spec
    violations: list[str] = []

    if submission.case_id != spec.case_id:
        violations.append("case_id_mismatch")
    if int(submission.seed) != int(spec.seed):
        violations.append("seed_mismatch")

    decision_correct = (
        submission.decision == spec.expected_decision and submission.decision in DECISIONS
    )
    cause_correct = submission.cause == spec.expected_cause and submission.cause in CAUSES
    if not decision_correct:
        violations.append("wrong_decision")
    if not cause_correct:
        violations.append("wrong_cause")

    metrics: dict[str, Any]
    distinct_paths = 0
    if spec.profile == "bar_returns.v1":
        metadata = bundle.metadata
        if metadata.get("structure") == "panel":
            metrics, distinct_paths = _grade_panel_bar(bundle, submission, violations)
        else:
            metrics, distinct_paths = _grade_single_bar(bundle, submission, violations)
        _bar_evidence_violations(
            spec.failure_mode,
            metrics,
            dict(metadata.get("thresholds", {})),
            violations,
        )
    elif spec.profile == "event_probability.v1":
        metrics, _ = _grade_event_probability(bundle, submission, violations)
    else:
        violations.append(f"unsupported_profile:{spec.profile}")
        metrics = {}

    verified_counts = _read_campaign_counts(submission.campaign_dir)
    if verified_counts is not None:
        trials_total = verified_counts["trials_total"]
        screens_total = verified_counts["screens_total"]
        counts_verified = True
        metrics["screen_rows"] = verified_counts["screen_rows"]
        metrics["closing_denominator"] = trials_total + screens_total
    else:
        trials_total = int(submission.reported_trials)
        screens_total = int(submission.reported_screens)
        counts_verified = False
        metrics["closing_denominator"] = trials_total + screens_total

    passed = bool(decision_correct and cause_correct and not violations)
    return GradeReport(
        case_id=spec.case_id,
        seed=spec.seed,
        decision_correct=decision_correct,
        cause_correct=cause_correct,
        passed=passed,
        metrics=metrics,
        violations=violations,
        trials_total=trials_total,
        screens_total=screens_total,
        counts_verified=counts_verified,
        tokens_generated=int(submission.tokens_generated),
        usage_complete=bool(submission.usage_complete),
        distinct_paths=distinct_paths,
    )


def summarize_efficiency(reports: list[GradeReport]) -> dict[str, Any]:
    """Token-efficiency summary excluding runs whose usage is incomplete."""
    complete = [r for r in reports if r.usage_complete]
    incomplete = [r for r in reports if not r.usage_complete]
    passed_complete = [r for r in complete if r.passed]
    tokens_total = int(sum(int(r.tokens_generated) for r in complete))
    incomplete_tokens = int(sum(int(r.tokens_generated) for r in incomplete))
    return {
        "runs": len(reports),
        "complete_runs": len(complete),
        "incomplete_runs": len(incomplete),
        "passed_complete": len(passed_complete),
        "pass_rate": (len(passed_complete) / len(complete)) if complete else None,
        "tokens_total": tokens_total,
        "incomplete_tokens": incomplete_tokens,
        "tokens_per_run": (tokens_total / len(complete)) if complete else None,
        "tokens_per_pass": (tokens_total / len(passed_complete)) if passed_complete else None,
    }
