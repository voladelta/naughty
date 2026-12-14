# DSL, Streams, TA & Cross-Sectional Reference

Read canonical docs for full AST contracts, error types, and indicator signatures:
- AST & validation: `docs/2-expression-dsl.md`, `docs/2.1-expression-ast-validation-and-errors.md`
- Session clocks & ranges: `docs/2.2-session-clocks-and-time-handling.md`
- Technical indicators & UDFs: `docs/2.3-technical-indicators-ta.md`
- Cross-sectional `.cs.*`: `docs/2.4-cross-sectional-operators-cs.md`
- Streams & funding: `docs/2.5-market-data-streams-and-funding.md`

## Stream Leaves & Unit Contract (`nt.*` / `naughty.streams`)

- **OHLCV:** `open_`, `high`, `low`, `close`, `volume`.
- **Freshness & seasoning:** `nt.listing_age(symbol=None)` (monotonic elapsed days since first finite bar; `NaN` pre-listing; never resets on gaps), `nt.active_age(symbol=None)` (contiguous active bars; resets to `0.0` on any gap), `nt.stale_bars(symbol=None)` (`0.0` fresh, `1.0+` forward-filled, `NaN` absent).
- **Auxiliary stream units (`OxArchive` & `Hyperliquid`):**
  - **Decimal ratios:** `premium`, `funding` (`+5 bps` = `0.0005`). On sub-hourly bars, forward-filled `funding` stays continuous for DSL guards while `PerpFundingModule` settles `1x/hour` on exact `:00` UTC (or uses `funding_settlement` if present).
  - **Native coin units:** `oi`, `buy_vol`, `sell_vol`, `bid_sz`, `ask_sz` (`OxArchive(legacy_nq_dir=...)` auto-unscales legacy book sizes by `/ 1000.0`).
  - **USD notional:** `l1_depth_usd` (`(bid_sz + ask_sz) * close`), `liq_buy_usd` (short liquidations -> forced buys), `liq_sell_usd` (long liquidations -> forced sells), `nt.stream("quote_vol")`.
  - **Quote price points:** `oracle_px`, `mark_px`, `spread` (`ask - bid`, or causal impact spread on `OxArchive` fast paths).
  - **Counts (`float64`):** `force_cancels` (sum-aggregated on resample).
  - **Custom / extended streams:** `nt.stream("name")` (e.g. `mid_px`, `impact_bid`, `impact_ask`, `impact_spread_bps`, `pos_*`, `of_*`, `vwap_breadth_pct`, `s2_fuel_*_usd`, `s3_trigger_skew_2pct`).

## Cross-Sectional Operators (`.cs.*` on `Expr[float]`)

- Operators: `.rank(pct=True)`, `.zscore()`, `.demean()`, `.winsorize(p=0.05)`, `.top(k)`, `.bottom(k)`, `.scale(gross=1.0, max_abs=None)`, `.neutralize(factor, *, gross=None, max_abs=None)`, `.long_short(*, top=None, bottom=None, sides="both"|"long"|"short", gross=1.0, max_abs=None, weight_by=None)`, `.sum()`, `.mean()`.
- Every operator accepts optional `where: Expr[bool] | None = None`, intersected with the active stage universe mask.
- **Stage scoping:** Stage-1 `Universe.by` masks `.cs.*` against `Universe.where`. Stage-2 `.cs.*` (Mode B `.weights` and Mode A `.long`/`.short`/`.size(rank_by=...)`) masks against the latched Stage-1 universe. Always apply `.tf(...)` **before** `.cs.*`.
- `.sum()` / `.mean()` broadcast across active lanes and emit `NaN` (never `0.0`) when zero active lanes are finite.

## Causal Stateful Ops & Session Clocks

- `nt.hold(enter, exit, *, on_conflict="exit"|"enter") -> Expr[bool]`: causal state latch.
- `expr.cooldown(bars)` / `nt.cooldown(source, bars)`: requires `Expr[bool]` and `bars >= 1`; greedy non-retriggering lockout (`t` fires, `t+1..t+bars-1` suppressed, re-arms at `t+bars`), checkpointed via `on_save()`/`on_load()`.
- `expr.value_when(cond, *, reset=None)`: O(1) causal float latch initialized to `NaN`; on same-bar conflict, `reset` clears first and finite `source[t]` latches immediately.
- `nt.in_session(tz, start, end, *, exclude=(), exclude_dates=(), exclude_month_days=(), sunday_start=None, skip_half_hour=False, weekdays=None) -> Expr[bool]`: DST-aware session gate.
- `nt.session_range(tz, start, end, *, weekdays=None, high_expr=None, low_expr=None) -> SessionRangeOutput(high, low, mid, width)`: supports `.on(symbol)` and `.tf(tf)`; resets each session and holds completed range until next session.

## TA Suite & Custom UDF Gotchas (`naughty.ta`)

- **Prefer attribute access on `bbands`:** `bb = bbands(close, 20, 2.0)` -> `bb.middle`, `bb.upper`, `bb.lower`, `bb.width`, `bb.pct_b` (4-tuple order is `(upper, mid, lower, width)`). `keltner` and `donchian` return 3-tuples `(middle, upper, lower)`.
- **Masked stats (`masked_mean`/`sum`/`std`/`max`/`min`):** scan a bounded `lookback` calendar-bar ring buffer defaulting to `max(period * 2, period + 14)`. Pass larger `lookback=` for sparse `<50%` masks; `plan.warmup_by_tf` reports `period` bars, so live hydration may need `lookback` bars.
- **`weekday_mask(tz="UTC", *, closed_bar=True)`:** `closed_bar=True` requires `tz="UTC"` for `00:00Z`-closing `.tf("1d")` bars on 24/7 perps; pass `closed_bar=False` for intraday or non-UTC bars.
- **`@nt.indicator(window=W, warmup=None, *, min_periods=None)`:** rolling NumPy window; `1 <= min_periods <= window` emits causal prefix slices as soon as `valid_count >= min_periods`.
- **`@nt.stateful_indicator` (`naughty.ta.StatefulIndicator`):** O(N) streaming class implementing `value`, `update(*args) -> float`, `reset()`, `save_state()`, `load_state()`. `Expr[float]` inputs bind to `update()`; scalar config goes in named `__init__()` kwargs (no name overlap with `update()`).
