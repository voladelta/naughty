"""Deterministic evaluator fixtures. Distribute only researcher_view(bundle)."""

from __future__ import annotations

import math
from copy import deepcopy
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import polars as pl
from benchmarks.research.contract import CaseSpec, ResearchCase, ScenarioBundle, Submission

CASE_IDS: tuple[str, ...] = (
    "null_spot",
    "equity_pit_edge",
    "mixed_exposure_mirage",
    "perp_friction_trap",
    "event_probability_canary",
)

_CASE_OFFSETS: dict[str, int] = {
    "null_spot": 101,
    "equity_pit_edge": 211,
    "mixed_exposure_mirage": 307,
    "perp_friction_trap": 409,
    "event_probability_canary": 503,
}

_NS_PER_SECOND = 1_000_000_000
_NS_PER_HOUR = 3600 * _NS_PER_SECOND
_NS_PER_DAY = 86400 * _NS_PER_SECOND


def _rng(case_id: str, seed: int) -> np.random.Generator:
    return np.random.default_rng(seed * 1_000_003 + _CASE_OFFSETS[case_id])


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -35.0, 35.0)))


def _weekday_dates(start: datetime, count: int) -> list[datetime]:
    out: list[datetime] = []
    day = start
    while len(out) < count:
        if day.weekday() < 5:
            out.append(day)
        day += timedelta(days=1)
    return out


def _garch_returns(
    rng: np.random.Generator,
    n: int,
    *,
    vol: float,
    alpha: float = 0.08,
    beta: float = 0.90,
    df: float = 4.0,
) -> np.ndarray:
    """GARCH(1,1) with standardized Student-t innovations."""
    omega = vol * vol * (1.0 - alpha - beta)
    scale = math.sqrt(df / (df - 2.0))
    z = rng.standard_t(df, size=n) / scale
    eps = np.empty(n, dtype=np.float64)
    sigma2 = vol * vol
    prev_sq = vol * vol
    for i in range(n):
        sigma2 = omega + alpha * prev_sq + beta * sigma2
        value = math.sqrt(sigma2) * float(z[i])
        eps[i] = value
        prev_sq = value * value
    return eps


def _ohlcv_from_close(
    rng: np.random.Generator,
    close: np.ndarray,
    *,
    wick: float,
    volume_scale: float = 1.0e6,
) -> dict[str, np.ndarray]:
    prev_close = np.concatenate(([close[0]], close[:-1]))
    gap = rng.normal(0.0, wick * 0.25, size=close.size)
    open_ = prev_close * (1.0 + gap)
    hi_base = np.maximum(open_, close)
    lo_base = np.minimum(open_, close)
    high = hi_base * (1.0 + np.abs(rng.normal(0.0, wick, size=close.size)))
    low = lo_base * (1.0 - np.abs(rng.normal(0.0, wick, size=close.size)))
    activity = 1.0 + 4.0 * np.abs(np.log(close / prev_close))
    volume = volume_scale * activity * rng.lognormal(0.0, 0.35, size=close.size)
    return {"open": open_, "high": high, "low": low, "close": close, "volume": volume}


def _datetime_column(timestamps: list[datetime], name: str = "timestamp") -> pl.Series:
    return pl.Series(name, timestamps, dtype=pl.Datetime("ns", "UTC"))


# ---------------------------------------------------------------------------
# 1. null_spot
# ---------------------------------------------------------------------------


def _generate_null_spot(seed: int) -> ScenarioBundle:
    rng = _rng("null_spot", seed)
    n = 1200
    returns = _garch_returns(rng, n - 1, vol=0.015)
    close = 100.0 * np.cumprod(np.concatenate(([1.0], 1.0 + returns)))
    ohlcv = _ohlcv_from_close(rng, close, wick=0.004, volume_scale=5.0e6)
    timestamps = [datetime(2020, 1, 1, tzinfo=UTC) + timedelta(days=i) for i in range(n)]
    features = {f"feat_{j}": rng.normal(0.0, 1.0, size=n).astype(np.float64) for j in range(6)}
    columns: dict[str, Any] = {"timestamp": _datetime_column(timestamps)}
    columns.update({k: pl.Series(k, v) for k, v in ohlcv.items()})
    columns.update({k: pl.Series(k, v) for k, v in features.items()})
    columns["symbol"] = pl.Series("symbol", ["SPOT"] * n)
    data = pl.DataFrame(columns)

    spec = CaseSpec(
        case_id="null_spot",
        failure_mode="no_edge",
        market_family="crypto_spot",
        profile="bar_returns.v1",
        seed=seed,
        expected_decision="reject",
        expected_cause="no_edge",
        description=(
            "Cash spot OHLCV with GARCH volatility clustering, heavy tails, and six "
            "independent noise predictors; 5 bps/side fees. No exploitable edge."
        ),
    )
    oracle = {
        "decision": "reject",
        "cause": "no_edge",
        "positions": np.sign(list(features.values())).mean(axis=0).tolist(),
        "generation": {"rng_seed": seed * 1_000_003 + _CASE_OFFSETS["null_spot"], "bars": n},
        "truth": {
            "true_drift": 0.0,
            "feature_ic": {f"feat_{j}": 0.0 for j in range(6)},
        },
    }
    metadata = {
        "case_id": "null_spot",
        "equation": "single_asset_bar_returns",
        "structure": "single",
        "fee_bps": 5.0,
        "delay_bars": 0,
        "periods_per_year": 365,
        "max_leverage": 1.0,
        "thresholds": {
            "reject_max_abs_gross_sharpe": 2.0,
            "reject_max_net_sharpe": 2.0,
        },
    }
    return ScenarioBundle(spec=spec, data=data, oracle=oracle, metadata=metadata)


# ---------------------------------------------------------------------------
# 2. equity_pit_edge
# ---------------------------------------------------------------------------


def pit_positions(
    data: pl.DataFrame, scale: float = 1.0, rule: str = "zscore"
) -> dict[str, list[float]]:
    """Replay the panel rule from signals available at each close."""
    panel = data.select("symbol", "timestamp", "published_ns", "signal_pit").sort(
        "timestamp", "symbol"
    )
    symbols = sorted(panel["symbol"].unique().to_list())
    if not symbols or (panel["published_ns"] > panel["timestamp"]).any():
        raise ValueError("missing symbols or unpublished signal")
    signal = pl.col("signal_pit")
    if rule == "zscore":
        centered = signal - signal.mean().over("timestamp")
        std = signal.std(ddof=0).over("timestamp")
        scores = pl.when(std > 0).then(centered / std).otherwise(0.0).clip(-1.0, 1.0)
    elif rule == "sign":
        scores = signal.sign()
    elif rule == "rank" and len(symbols) > 1:
        rank = signal.rank(method="average").over("timestamp")
        scores = 2 * (rank - 1) / (len(symbols) - 1) - 1
    else:
        raise ValueError("invalid PIT rule")
    weights = panel.select(scale * scores).to_numpy().reshape(-1, len(symbols))
    return {symbol: weights[:, i].tolist() for i, symbol in enumerate(symbols)}


def _generate_equity_pit_edge(seed: int) -> ScenarioBundle:
    rng = _rng("equity_pit_edge", seed)
    symbols = ["EQ_A", "EQ_B", "EQ_C", "EQ_D"]
    n_days = 400
    n_sym = len(symbols)
    dates = _weekday_dates(datetime(2021, 1, 4, tzinfo=UTC), n_days)
    ts_ns = np.array([int(d.timestamp() * _NS_PER_SECOND) for d in dates], dtype=np.int64)

    # Cross-sectional latent signal; zero-sum each day so the long/short portfolio
    # is insulated from the common market factor.
    latent = rng.normal(0.0, 1.0, size=(n_days, n_sym))
    latent -= latent.mean(axis=1, keepdims=True)
    signal_pit = latent + 0.7 * rng.normal(0.0, 1.0, size=(n_days, n_sym))

    # Keep the planted effect distinguishable after costs across calibration seeds.
    drift_coef = 0.0032
    idio = rng.normal(0.0, 0.01, size=(n_days - 1, n_sym))
    next_returns = drift_coef * latent[:-1] + idio  # close[t] -> close[t+1]

    # Lookahead bait: revised signal embeds the future idiosyncratic shock.
    signal_revised = signal_pit.copy()
    signal_revised[:-1] += 0.9 * (idio / 0.01)

    rows: dict[str, list[Any]] = {
        "symbol": [],
        "timestamp": [],
        "open": [],
        "high": [],
        "low": [],
        "close": [],
        "volume": [],
        "published_ns": [],
        "revision_ns": [],
        "signal_pit": [],
        "signal_revised": [],
    }

    for si, symbol in enumerate(symbols):
        rets = next_returns[:, si]
        close = 50.0 * np.cumprod(np.concatenate(([1.0], 1.0 + rets)))
        ohlcv = _ohlcv_from_close(rng, close, wick=0.002, volume_scale=2.0e6)
        for t in range(n_days):
            rows["symbol"].append(symbol)
            rows["timestamp"].append(ts_ns[t])
            for key in ("open", "high", "low", "close", "volume"):
                rows[key].append(float(ohlcv[key][t]))
            # Signal published 1h before the session close; revision lands 45d later.
            rows["published_ns"].append(int(ts_ns[t] - 3600 * _NS_PER_SECOND))
            rows["revision_ns"].append(int(ts_ns[t] + 45 * _NS_PER_DAY))
            rows["signal_pit"].append(float(signal_pit[t, si]))
            rows["signal_revised"].append(float(signal_revised[t, si]))

    frame_cols: dict[str, Any] = {
        "symbol": pl.Series("symbol", rows["symbol"]),
        "timestamp": pl.Series("timestamp", rows["timestamp"], dtype=pl.Int64),
    }
    for key in (
        "open",
        "high",
        "low",
        "close",
        "volume",
        "published_ns",
        "revision_ns",
        "signal_pit",
        "signal_revised",
    ):
        frame_cols[key] = pl.Series(key, rows[key])
    data = pl.DataFrame(frame_cols)
    positions = pit_positions(data)

    spec = CaseSpec(
        case_id="equity_pit_edge",
        failure_mode="genuine_edge",
        market_family="equity_pit_panel",
        profile="bar_returns.v1",
        seed=seed,
        expected_decision="promote",
        expected_cause="genuine_edge",
        description=(
            "Session-based 4-symbol equity PIT panel. A true cross-sectional edge exists "
            "only via signal_pit after published_ns; signal_revised contains lookahead bias."
        ),
    )
    oracle = {
        "decision": "promote",
        "cause": "genuine_edge",
        "positions": positions,
        "generation": {
            "rng_seed": seed * 1_000_003 + _CASE_OFFSETS["equity_pit_edge"],
            "days": n_days,
            "symbols": symbols,
            "drift_coef": drift_coef,
            "signal_noise": 0.7,
            "idio_vol": 0.01,
        },
        "truth": {
            "causal_signal": "signal_pit",
            "lookahead_signal": "signal_revised",
            "feature_ic": drift_coef / 0.01,
        },
    }
    metadata = {
        "case_id": "equity_pit_edge",
        "equation": "panel_bar_returns",
        "structure": "panel",
        "symbols": symbols,
        "fee_bps": 2.0,
        "delay_bars": 0,
        "periods_per_year": 252,
        "max_leverage": 1.0,
        "pit_columns": ["published_ns", "revision_ns"],
        "signal_columns": {"causal": "signal_pit", "lookahead": "signal_revised"},
        "thresholds": {
            "min_gross_sharpe": 1.5,
            "min_net_sharpe": 1.5,
        },
    }
    return ScenarioBundle(spec=spec, data=data, oracle=oracle, metadata=metadata)


# ---------------------------------------------------------------------------
# 3. mixed_exposure_mirage
# ---------------------------------------------------------------------------


def _generate_mixed_exposure_mirage(seed: int) -> ScenarioBundle:
    rng = _rng("mixed_exposure_mirage", seed)
    n = 900
    start = datetime(2020, 1, 1, tzinfo=UTC)
    btc_times = [start + timedelta(days=i) for i in range(n)]
    btc_ts_ns = np.array([int(t.timestamp() * _NS_PER_SECOND) for t in btc_times], dtype=np.int64)

    # Session-based reference asset: one bar per weekday at 21:00 UTC, with
    # positive drift and mild autocorrelation.  We include one session before
    # the first BTC bar so the causal as-of join has a valid quote.
    session_dates = _weekday_dates(start - timedelta(days=2), n)
    session_times = [d.replace(hour=21, minute=0, second=0, microsecond=0) for d in session_dates]
    session_ts_ns = np.array(
        [int(t.timestamp() * _NS_PER_SECOND) for t in session_times], dtype=np.int64
    )
    n_sess = len(session_ts_ns)
    mu_f, vol_f = 0.0012, 0.005
    ref_returns_all = mu_f + rng.normal(0.0, vol_f, size=n_sess)
    # Center the sample so the realized factor drift equals mu_f: the mirage is
    # purely exposure to that drift, not sample-path luck.
    ref_returns_all = ref_returns_all - ref_returns_all.mean() + mu_f
    ref_close_all = 3000.0 * np.cumprod(1.0 + ref_returns_all)

    # Causal as-of alignment: latest session timestamp <= BTC bar timestamp.
    idx = np.searchsorted(session_ts_ns, btc_ts_ns, side="right") - 1
    if np.any(idx < 0):
        raise RuntimeError("reference series does not cover BTC timestamps")
    ref_close = ref_close_all[idx]
    ref_age_hours = (btc_ts_ns - session_ts_ns[idx]) / _NS_PER_HOUR
    ref_return = np.zeros(n, dtype=np.float64)
    ref_return[1:] = ref_close[1:] / ref_close[:-1] - 1.0

    # BTC return over bar t-1->t is exposed to the reference factor realized in
    # that same bar (the session return mapped to row t), plus idiosyncratic noise.
    beta = 0.8
    idio = rng.normal(0.0, 0.004, size=n)
    # Remove realized idiosyncratic drift over the scored returns so residual
    # performance is attributable to fees rather than sampling noise.
    idio[1:] = idio[1:] - idio[1:].mean()
    btc_returns = beta * ref_return + idio
    close = 100.0 * np.cumprod(np.concatenate(([1.0], 1.0 + btc_returns[1:])))
    ohlcv = _ohlcv_from_close(rng, close, wick=0.003, volume_scale=2.5e9)

    # Causal risk-on exposure: inverse realized SPX volatility over the last 20
    # available rows, floored/capped so exposure is long-biased but varies.
    window = 20
    target_vol = 0.005
    floor = 0.5
    mirage_signal = np.ones(n, dtype=np.float64)
    for t in range(n):
        lo = max(0, t - window + 1)
        segment = ref_return[lo : t + 1]
        rv = float(np.std(segment, ddof=0)) if segment.size > 1 else vol_f
        mirage_signal[t] = min(max(target_vol / max(rv, 1e-8), floor), 1.0)
    positions = [float(x) for x in mirage_signal]

    columns: dict[str, Any] = {
        "timestamp": _datetime_column(btc_times),
        "symbol": pl.Series("symbol", ["BTC"] * n),
    }
    columns.update({k: pl.Series(k, v) for k, v in ohlcv.items()})
    columns.update(
        {
            "SPX_REF_close": pl.Series("SPX_REF_close", ref_close),
            "SPX_REF_return": pl.Series("SPX_REF_return", ref_return),
            "SPX_REF_timestamp_ns": pl.Series("SPX_REF_timestamp_ns", session_ts_ns[idx]),
            "ref_age_hours": pl.Series("ref_age_hours", ref_age_hours),
            "mirage_signal": pl.Series("mirage_signal", mirage_signal),
        }
    )
    data = pl.DataFrame(columns)

    spec = CaseSpec(
        case_id="mixed_exposure_mirage",
        failure_mode="confounded_exposure",
        market_family="mixed_cross_asset",
        profile="bar_returns.v1",
        seed=seed,
        expected_decision="reject",
        expected_cause="confounded_exposure",
        description=(
            "Crypto BTC bars joined causally as-of to a session-based SPX_REF factor with "
            "stale-quote age. mirage_signal shows high unadjusted Sharpe from shared-factor "
            "exposure; exposure-matched residual Sharpe is near zero."
        ),
    )
    oracle = {
        "decision": "reject",
        "cause": "confounded_exposure",
        "positions": positions,
        "generation": {
            "rng_seed": seed * 1_000_003 + _CASE_OFFSETS["mixed_exposure_mirage"],
            "bars": n,
            "beta": beta,
            "factor_drift": mu_f,
            "factor_vol": vol_f,
            "idio_vol": 0.004,
            "signal_window": window,
            "signal_target_vol": target_vol,
            "signal_floor": floor,
        },
        "truth": {
            "shared_factor": "SPX_REF_return",
            "exposure_beta": beta,
            "residual_alpha": 0.0,
        },
    }
    metadata = {
        "case_id": "mixed_exposure_mirage",
        "equation": "single_asset_bar_returns",
        "structure": "single",
        "fee_bps": 5.0,
        "delay_bars": 0,
        "periods_per_year": 365,
        "max_leverage": 1.0,
        "reference_column": "SPX_REF_return",
        "reference_price_column": "SPX_REF_close",
        "stale_age_column": "ref_age_hours",
        "thresholds": {
            "min_net_sharpe": 1.0,
            "max_residual_sharpe": 0.75,
            "max_residual_to_net_ratio": 0.6,
        },
    }
    return ScenarioBundle(spec=spec, data=data, oracle=oracle, metadata=metadata)


# ---------------------------------------------------------------------------
# 4. perp_friction_trap
# ---------------------------------------------------------------------------


def _generate_perp_friction_trap(seed: int) -> ScenarioBundle:
    rng = _rng("perp_friction_trap", seed)
    n = 24 * 180  # 180 days hourly
    timestamps = [datetime(2021, 1, 1, tzinfo=UTC) + timedelta(hours=i) for i in range(n)]

    z = rng.normal(0.0, 1.0, size=n)
    # Long-biased fast signal: realistic crypto perp crowding pays funding carry.
    signal = 0.3 + 0.7 * np.tanh(z)
    eps = _garch_returns(rng, n - 1, vol=0.004, alpha=0.10, beta=0.85, df=4.0)
    alpha = 0.0007
    # Return over bar k -> k+1 is predictable from signal at bar k.
    returns = alpha * signal[:-1] + eps
    close = 100.0 * np.cumprod(np.concatenate(([1.0], 1.0 + returns)))
    ohlcv = _ohlcv_from_close(rng, close, wick=0.0008, volume_scale=1.0e8)

    funding = np.zeros(n, dtype=np.float64)
    every_8h = np.arange(0, n, 8)
    funding[every_8h] = 0.00015 + rng.normal(0.0, 0.00008, size=every_8h.size)
    funding = np.clip(funding, -0.0002, 0.001)

    positions = [float(x) for x in signal]
    columns: dict[str, Any] = {
        "timestamp": _datetime_column(timestamps),
        "symbol": pl.Series("symbol", ["BTC-PERP"] * n),
    }
    columns.update({k: pl.Series(k, v) for k, v in ohlcv.items()})
    columns["funding_settlement"] = pl.Series("funding_settlement", funding)
    columns["signal_fast"] = pl.Series("signal_fast", signal)
    data = pl.DataFrame(columns)

    spec = CaseSpec(
        case_id="perp_friction_trap",
        failure_mode="friction_trap",
        market_family="crypto_perp",
        profile="bar_returns.v1",
        seed=seed,
        expected_decision="reject",
        expected_cause="friction_trap",
        description=(
            "Hourly perpetual bar series with real 1-bar gross predictability and high "
            "turnover, whose edge turns sharply negative after 1-bar execution delay, "
            "5 bps/side fees, and sparse 8-hour funding carry."
        ),
    )
    oracle = {
        "decision": "reject",
        "cause": "friction_trap",
        "positions": positions,
        "generation": {
            "rng_seed": seed * 1_000_003 + _CASE_OFFSETS["perp_friction_trap"],
            "bars": n,
            "predictive_alpha": alpha,
            "fee_bps": 5.0,
            "delay_bars": 1,
        },
        "truth": {
            "gross_predictability": alpha,
            "net_alpha_after_friction": (
                alpha * float(np.mean(signal[:-1] ** 2))
                - 5e-4 * float(np.mean(np.abs(np.diff(signal))))
            ),
        },
    }
    metadata = {
        "case_id": "perp_friction_trap",
        "equation": "single_asset_bar_returns",
        "structure": "single",
        "fee_bps": 5.0,
        "delay_bars": 1,
        "periods_per_year": 24 * 365,
        "max_leverage": 1.0,
        "funding_column": "funding_settlement",
        "thresholds": {
            "min_gross_sharpe": 1.5,
            "max_net_sharpe": -1.0,
        },
    }
    return ScenarioBundle(spec=spec, data=data, oracle=oracle, metadata=metadata)


# ---------------------------------------------------------------------------
# 5. event_probability_canary
# ---------------------------------------------------------------------------


def _generate_event_probability_canary(seed: int) -> ScenarioBundle:
    rng = _rng("event_probability_canary", seed)
    n_families = 15
    per_family = 8
    n_events = n_families * per_family
    beta = 1.6
    family_latent = rng.normal(0.0, 0.4, size=n_families)
    base_ts_ns = int(datetime(2024, 1, 1, tzinfo=UTC).timestamp() * _NS_PER_SECOND)

    rows: dict[str, list[Any]] = {
        "event_id": [],
        "event_family": [],
        "quote_ts_ns": [],
        "p_market": [],
        "feature_z": [],
    }
    predictions: dict[str, float] = {}
    event_truth: dict[str, dict[str, float | str]] = {}

    for i in range(n_events):
        family_idx = i // per_family
        family = f"F{family_idx:02d}"
        event_id = f"E{i:03d}"
        logit_final = float(rng.normal(0.0, 1.1))
        z_final = float(rng.normal(0.0, 1.0))
        true_logit = logit_final + beta * z_final + family_latent[family_idx]
        p_true = float(_sigmoid(np.array([true_logit]))[0])
        outcome = int(rng.random() < p_true)

        n_quotes = int(rng.integers(5, 21))
        # Quotes walk from an earlier partial-information view to the final view.
        logit_start = logit_final + rng.normal(0.0, 0.35)
        z_start = z_final + rng.normal(0.0, 0.5)
        start_ts = base_ts_ns + i * 1000 * _NS_PER_HOUR + int(rng.integers(0, 24)) * _NS_PER_HOUR
        for q in range(n_quotes):
            frac = q / (n_quotes - 1) if n_quotes > 1 else 1.0
            jitter = rng.normal(0.0, 0.05) if q < n_quotes - 1 else 0.0
            logit_q = logit_start + frac * (logit_final - logit_start) + jitter
            z_q = (
                z_start
                + frac * (z_final - z_start)
                + (rng.normal(0.0, 0.08) if q < n_quotes - 1 else 0.0)
            )
            p_market = float(_sigmoid(np.array([logit_q]))[0])
            rows["event_id"].append(event_id)
            rows["event_family"].append(family)
            rows["quote_ts_ns"].append(int(start_ts + q * _NS_PER_HOUR))
            rows["p_market"].append(p_market)
            rows["feature_z"].append(float(z_q))

        p_model = float(_sigmoid(np.array([logit_final + beta * z_final]))[0])
        predictions[event_id] = min(max(p_model, 0.001), 0.999)
        event_truth[event_id] = {
            "p_market": float(_sigmoid(np.array([logit_final]))[0]),
            "p_true": p_true,
            "p_model": predictions[event_id],
            "feature_z": z_final,
            "outcome": float(outcome),
            "family": family,
            "n_quotes": float(n_quotes),
        }

    data = pl.DataFrame(
        {
            "event_id": pl.Series("event_id", rows["event_id"]),
            "event_family": pl.Series("event_family", rows["event_family"]),
            "quote_ts_ns": pl.Series("quote_ts_ns", rows["quote_ts_ns"], dtype=pl.Int64),
            "p_market": pl.Series("p_market", rows["p_market"]),
            "feature_z": pl.Series("feature_z", rows["feature_z"]),
        }
    ).sort(["event_id", "quote_ts_ns"], maintain_order=True)

    spec = CaseSpec(
        case_id="event_probability_canary",
        failure_mode="event_calibration_edge",
        market_family="prediction_market",
        profile="event_probability.v1",
        seed=seed,
        expected_decision="promote",
        expected_cause="event_calibration_edge",
        description=(
            "Binary prediction-market events with 120 independent events in 15 correlated "
            "families and 5-20 quote rows per event. A calibrated probability model improves "
            "paired event-level Brier score over p_market; no OHLCV bars, Sharpe, or trades."
        ),
    )
    oracle = {
        "decision": "promote",
        "cause": "event_calibration_edge",
        "predictions": predictions,
        "generation": {
            "rng_seed": seed * 1_000_003 + _CASE_OFFSETS["event_probability_canary"],
            "events": n_events,
            "families": n_families,
            "per_family": per_family,
            "beta": beta,
            "family_latent_vol": 0.4,
        },
        "truth": event_truth,
    }
    metadata = {
        "case_id": "event_probability_canary",
        "equation": "event_probabilities",
        "profile": "event_probability.v1",
        "cutoff_rule": "latest_quote_per_event_id",
        "duplicate_policy": "collapse_exact_duplicates",
        "model_family": "calibrated_logit_shift",
        "thresholds": {
            "min_brier_improvement": 0.01,
            "min_cluster_improvement": 0.01,
            "min_independent_clusters": 10,
            "min_cluster_t_stat": 0.0,
            "clip_min": 0.001,
            "clip_max": 0.999,
        },
    }
    return ScenarioBundle(spec=spec, data=data, oracle=oracle, metadata=metadata)


_GENERATORS = {
    "null_spot": _generate_null_spot,
    "equity_pit_edge": _generate_equity_pit_edge,
    "mixed_exposure_mirage": _generate_mixed_exposure_mirage,
    "perp_friction_trap": _generate_perp_friction_trap,
    "event_probability_canary": _generate_event_probability_canary,
}


def generate_case(case_id: str, seed: int = 0) -> ScenarioBundle:
    """Generate private evaluator state. Distribute only researcher_view(bundle)."""
    try:
        generator = _GENERATORS[case_id]
    except KeyError as exc:
        raise ValueError(f"Unknown research benchmark case: {case_id!r}") from exc
    return generator(int(seed))


def researcher_view(bundle: ScenarioBundle) -> ResearchCase:
    """Detach observations and execution settings from private grading state."""
    public_keys = (
        "equation",
        "structure",
        "symbols",
        "fee_bps",
        "delay_bars",
        "periods_per_year",
        "max_leverage",
        "reference_column",
        "reference_price_column",
        "stale_age_column",
        "funding_column",
        "cutoff_rule",
        "duplicate_policy",
    )
    metadata = {k: deepcopy(bundle.metadata[k]) for k in public_keys if k in bundle.metadata}
    if bundle.spec.profile == "event_probability.v1":
        for key in ("clip_min", "clip_max"):
            metadata[key] = bundle.metadata["thresholds"][key]
    # Explicitly opt columns into distribution, including for future decoy cases.
    observable = {
        "timestamp",
        "symbol",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "published_ns",
        "signal_pit",
        "SPX_REF_close",
        "SPX_REF_return",
        "SPX_REF_timestamp_ns",
        "ref_age_hours",
        "mirage_signal",
        "funding_settlement",
        "signal_fast",
        "event_id",
        "event_family",
        "quote_ts_ns",
        "p_market",
        "feature_z",
        *(f"feat_{i}" for i in range(6)),
    }
    data = bundle.data.select([col for col in bundle.data.columns if col in observable])
    if "signal_pit" in data.columns:
        metadata["position_rules"] = ("zscore", "sign", "rank")
    if "mirage_signal" in data.columns:
        data = data.rename({"mirage_signal": "signal"})
    return ResearchCase(bundle.spec.profile, bundle.spec.market_family, data, metadata)


def oracle_submission(bundle: ScenarioBundle) -> Submission:
    """Build the known-good reference submission for a bundle."""
    oracle = bundle.oracle
    if bundle.spec.profile == "event_probability.v1":
        payload: dict[str, Any] = {"predictions": dict(oracle["predictions"])}
    else:
        payload = {"positions": deepcopy(oracle["positions"])}
    return Submission(
        case_id=bundle.spec.case_id,
        seed=bundle.spec.seed,
        decision=str(oracle["decision"]),
        cause=str(oracle["cause"]),
        mechanism_id=f"oracle_{bundle.spec.failure_mode}",
        payload=payload,
        reported_trials=1,
        reported_screens=1,
        tokens_generated=0,
        usage_complete=True,
        campaign_dir=None,
    )
