# DSL, Streams, TA & Cross-Sectional Gotchas

Read canonical docs for full AST specs, error types, and complete function signatures:
- `docs/2-expression-dsl.md` (`2.1` AST/errors, `2.2` session clocks, `2.3` TA & UDFs, `2.4` `.cs.*`, `2.5` streams & funding)

## Auxiliary Stream Unit Contract (`OxArchive` & `Hyperliquid`)

- **Decimal ratios:** `premium`, `funding` (`+5 bps` = `0.0005`). On sub-hourly bars, forward-filled `funding` stays continuous for DSL guards while `PerpFundingModule` settles at UTC hour crossings. If no bar closes at `:00` (e.g. with `45m` bars), settlement can occur on the first bar after the boundary when the gap between bars is at most one hour. For the first observation or a longer gap, the continuous-rate calculation looks back one nominal bar for a boundary crossing. Explicit `funding_settlement` takes precedence.
- **Native coin units:** `oi`, `buy_vol`, `sell_vol`, `bid_sz`, `ask_sz`.
- **USD notional:** `l1_depth_usd` (`(bid_sz + ask_sz) * close` on OxArchive historical paths vs. `(bid_sz + ask_sz) * mid` in live quotes), `liq_buy_usd` (short liq -> forced buy), `liq_sell_usd` (long liq -> forced sell), `nt.stream("quote_vol")` (falls back to `volume * close` on OxArchive trade-synth paths).
- **Quote price points:** `oracle_px`, `mark_px`, `spread` (`ask - bid`, or `impact_ask - impact_bid` on `OxArchive` fast paths—distinct from `impact_spread_bps`).
- **Counts (`float64`):** `force_cancels` (sum-aggregated on resample).
- **Adapter stream validation:** strategies with `.use(adapter)` cannot reference ad-hoc `nt.stream("col")` columns not provided by an attached adapter (`inspect()` raises `CompilationError`; without attached adapters it only warns).

## Cross-Sectional (`.cs.*`) Scoping

- Stage-1 `Universe.by` masks `.cs.*` against `Universe.where` so rejected coins do not distort percentiles.
- Stage-2 `.cs.*` masks against the latched Stage-1 PIT universe. Apply `.tf(...)` before `.cs.*`.
- Every `.cs.*` op accepts optional `where: Expr[bool] | None = None` intersected with the active stage mask.
- `.cs.sum()` and `.cs.mean()` broadcast across active lanes and emit `NaN` (not `0.0`) when zero active lanes are finite.

## Stateful Ops & TA Gotchas

- **`expr.cooldown(bars)`:** requires `Expr[bool]` and `bars >= 1`; greedy non-retriggering lockout (`t` fires, `t+1..t+bars-1` suppressed, re-arms at `t+bars`).
- **`expr.value_when(cond, *, reset=None)`:** starts at `NaN`; on same-bar conflict, `reset` clears first and finite `source[t]` latches immediately.
- **`nt.session_range(...)`:** resets on each new session (handles overnight wraps and DST) and holds the completed range until the next session.
- **`nt.ta.bbands(...)` / `expr.bbands(...)`:** prefer attributes `bb.mid`, `bb.upper`, `bb.lower`, `bb.pct_b`, and normalized decimal `bb.width` (4-tuple order is `(upper, mid, lower, width)`). `nt.ta.keltner(...)` and `nt.ta.donchian(...)` return `(mid, upper, lower)`.
- **`masked_*` stats:** ring buffer defaults to `lookback = max(period * 2, period + 14)`. Pass a larger `lookback=` for sparse `<50%` masks; `plan.warmup_by_tf` reports `period` bars, so live hydration may need `lookback` bars.
- **`weekday_mask(tz="UTC", *, closed_bar=True)`:** `closed_bar=True` requires `tz="UTC"` for `00:00Z`-closing `.tf("1d")` bars; pass `closed_bar=False` for intraday or non-UTC bars.
- **`@nt.indicator(window=W, *, min_periods=None)`:** `1 <= min_periods <= window` (default `None` requires `valid_count >= window`) passes the available history up to `window` samples once warm. A nonfinite input tuple yields `NaN` without advancing the window or count. The decorator also accepts string parameter-name refs (e.g. `window="lookback", min_periods="period"`).
- **`@nt.stateful_indicator`:** class must declare a `value` float attribute/field and implement `reset()`, `save_state() -> dict[str, Any]` and `load_state(state: Mapping[str, Any]) -> None`. `Expr[float]` inputs bind to `update(*args) -> float`; scalar config goes in named `__init__()` kwargs with no name overlap with `update()`.

## Continuous Capped Forecasts

Compose multi-speed continuous forecasts directly from pure expressions (no new AST nodes needed, preserving CSE and live parity):

```python
bar_vol = nt.ta.ret_vol(vol_lookback, log=True).clip(lower=vol_floor)
raw = (nt.ta.ema(fast) - nt.ta.ema(slow)) / (nt.close * bar_vol)
forecast = (raw * frozen_scalar).clip(-20.0, 20.0)
combined = (w1 * f1 + w2 * f2) * frozen_fdm
weight = (combined.clip(-20.0, 20.0) / 10.0) * (target_vol / (bar_vol * sqrt_ppy))
```

- **Frozen calibration:** Estimate per-speed scalars (`10 / mean(|raw|)`) and the bounded forecast diversification multiplier (FDM) on development data only, pooled across instruments, and freeze them as constants before validation. Full-sample scalars leak; expanding scalars depend on start date; EWMA scalars normalize away real regime shifts in signal strength (if using causal adaptive scaling, lag by 1 bar with an explicit `min_periods` floor). Count every speed set tried as a trial.
- **Zero-volatility liquidation trap:** Unfloored `vol == 0` produces `NaN`, Mode B coerces `NaN` weights to `0.0`, and `always_close_zero=True` liquidates held positions even when `drift > 0`. Always apply a volatility floor and verify warmup.
- See [continuous forecast](../examples/continuous_forecast.py) for a worked offline example with paired `stress_test` / `cost_drag` checks.

## Binding

Subscript leaves with `close["BTC"]` and scope compound expressions with `.on("BTC")`. Apply `.tf(...)` once at or above the base timeframe. Use `.lag(n)` for past values with `n >= 1`. Check [custom indicator](../examples/custom_indicator.py) for a worked example.
