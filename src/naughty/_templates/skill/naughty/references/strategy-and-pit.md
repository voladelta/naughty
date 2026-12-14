# Strategy Authoring, PIT Universe & Multi-Sleeve Reference

Read canonical docs for full builder specs, OMS invariants, and state machines:
- Builder & specs: `docs/3-strategy-authoring.md`, `docs/3.1-strategy-builder-and-specs.md`
- PIT Universe & portfolios: `docs/3.2-pit-universe-and-portfolio-models.md`
- Static inspection (`StrategyPlan`): `docs/3.3-strategy-plan-and-static-inspection.md`
- Templates (`@nt.strategy`): `docs/3.4-parameterized-templates.md`
- Mode A / Mode B OMS internals: `docs/4.2-order-management-mode-a-executor.md`, `docs/4.3-order-management-mode-b-executor-and-rebalancer.md`

## Mode A: Discrete Entries, Exits & Sizing (`nt.Strategy`)

- **Entries:** `.long(enter=..., exit=False, order=..., reenter=..., on_opposite=...)` and `.short(...)`.
  - `Order.limit(pct=|offset=|at=..., post_only=False, expire=None, dynamic=False)`: `post_only=True` auto-sets `plan.min_resolution == "tick"`. `dynamic=True` requires `at=` and `sl_anchor="fill_price"`, repricing/resizing unfilled working limits while armed.
  - `Order.stop(pct=|offset=|at=..., expire=None)`.
  - `.entry_conflict("skip"|"oco")`: `"oco"` submits paired resting stop/limit OCO straddles when both sides fire on a flat bar (requires non-market orders on both sides and `sl_anchor="fill_price"`).
  - `.long_limit_ladder(*levels)`: 2–5 absolute bid levels with shared reduce-only dynamic absolute `take_profit` and per-level `size(pct_equity=...)` (single-symbol backtest only; total allocation capped by `max_gross`).
- **Sizing:** `.size(pct_equity=|risk_pct=|equal_weight=|qty=..., max_slots=..., rank_by=...)`. `risk_pct=` requires a shared or per-active-side `.stop_loss`. Pairing `max_slots` with a ranked `Universe` requires `rank_by=`.
- **Exits:**
  - `.stop_loss(...)` / `.take_profit(...)`: accept shared (`pct=`, `offset=`, `at=`) OR Mode-A directional (`long_*=`/`short_*=` or `long=`/`short=nt.PriceRule(...)`), never mixed.
  - `dynamic=True` on `.stop_loss` / `.take_profit` (Mode A + `sl_anchor="fill_price"`, incompatible with `.scale_out`): re-rests the order each bar close; `arm_on_close=True` defers initial SL/TP spawn until the fill bar closes.
  - `.trailing_stop(pct=|offset=...)`, `.scale_out(fraction=0.5, *, target=|long_target=/short_target=, be_trigger=, be_offset=, ...)` (supports directional runner targets and `runner_max_hold`), `.max_hold("30b"|"24h")`, `.session_flatten("09:30", tz="America/New_York")`.

## Mode B: Weights & Two-Phase PIT `nt.Universe`

- **Universe construction:** `nt.Universe(...)`, `nt.Universe.top_k(k, *, by=..., where=None, every=None, anchor=None, buffer=0, min_age=None, min_size=None, max_stale="1d", on_drop="hold", exclude=())`, or `nt.Universe.bottom_k(...)`. Attach via `.universe(spec)`.
- **Ranked defaults:** `every="1d"` (auto-lifted to `base_tf` when `base_tf > 1d`; `"base"` re-evaluates every bar; `anchor` defaults to Monday `1970-01-05` UTC for `7d`/`1w` multiples), `max_stale="1d"` (`None` when unranked; pass `max_stale=None` to opt out).
- **Two-phase PIT liveness:**
  1. *At reconstitution:* candidate must pass `min_age`, `where`, `isfinite(by)`, base-TF freshness, and non-ffilled activity across every HTF referenced in `by`. Underfill (`eligible < min_size`) emits all-`False` without advancing the latched bucket, preserving `prev_latched` for `buffer` hysteresis.
  2. *Between reconstitutions:* breaching `max_stale` or `ffill_limit` triggers immediate mid-cycle delisting flattens (`diagnose()["universe_drop_exits"]`): Mode B market-closes open legs before the `every=` check; Mode A cancels resting entries (freeing `max_slots`) and closes open positions when stale or `on_drop="exit"`.
- **Mode B `.weights(...)`:** `.weights(target=None, *, model=None, every=None, drift=None, rel_drift=None, always_close_zero=True, drift_mode=None, order=Order.market())` (supports `Order.market()`, `Order.post_only(...)`, `Order.limit_chase(...)`, `Order.twap(...)`). Mode B `.stop_loss` supports shared rules + `ref="rebalance_px"`, `cooldown="next_rebalance"`, `resting=True`.
- **Staleness controls:** `ffill_limit` accepts `int` bars or wall duration (`"1h"`, `"30m"`). Mode B `stale_position="flatten"|"hold"` (default `"flatten"`) controls whether stale symbols flatten or hold across `run`, `sweep`, `paper`, `live`, `verify_parity`, and validation runners.

## Multi-Sleeve Composition & `@nt.strategy` Templates

- **Multi-sleeve (`naughty.portfolio`):** `nt.CausalBarRollup(target_timeframe, ...)` + `nt.SleeveSpec(name, model, *, timeframe=None, weight_scale=1.0, enabled=True)` + `nt.CompositePortfolioModel(sleeves, *, base_timeframe="1m", max_long_weight_per_symbol=None, max_short_weight_per_symbol=None, max_gross_leverage=None, cap_mode="sleeve_gross"|"net", exclude_symbols=(), allocator=None)` + `nt.EwmaVolTargetAllocator(...)`.
- **Templates:** Decorate a factory with `@nt.strategy` using `Annotated[int, nt.Range(start, stop, step)] = default` (`stop` is inclusive) or `nt.Choice(*opts)`. Call `tmpl(...)` for a concrete `Strategy`, or pass `tmpl` directly to `nt.sweep`, `nt.mcpt`, or `nt.walk_forward`.
- **Static check:** Always run `plan = strat.inspect(timeframe=...)` before loading data.
