# Strategy Authoring, PIT Universe & Multi-Sleeve Gotchas

Read canonical docs for full builder signatures, specs, and OMS state machines:
- `docs/3-strategy-authoring.md` (`3.1` builder/specs, `3.2` PIT universe & portfolios, `3.3` `StrategyPlan`, `3.4` `@nt.strategy`)
- `docs/4.2-order-management-mode-a-executor.md`, `docs/4.3-order-management-mode-b-executor-and-rebalancer.md`

## Mode A Constraints

- **`Order.limit(post_only=True)`** auto-sets `plan.min_resolution == "tick"` (fails `inspect()` if attached adapters lack tick support).
- **`Order.limit(at=..., dynamic=True)`** requires `at=` and `sl_anchor="fill_price"`.
- **`.entry_conflict("oco")`** submits paired resting OCO straddles when both sides fire on a flat bar; requires non-market orders on both sides and `sl_anchor="fill_price"`.
- **`.long_limit_ladder(*levels)`** supports 2–5 absolute bid levels with one shared reduce-only dynamic `take_profit`; single-symbol backtest only.
- **`.size(risk_pct=...)`** requires a shared or per-active-side `.stop_loss`. Pairing `max_slots` with a ranked `Universe` requires `rank_by=`.
- **`.stop_loss` / `.take_profit` with `dynamic=True`:** Mode A + `sl_anchor="fill_price"` only, incompatible with `.scale_out`. `arm_on_close=True` requires `dynamic=True` + `sl_anchor="fill_price"` and defers initial bracket placement until the fill bar closes.

## Two-Phase PIT `nt.Universe` & Mode B

- **Ranked defaults (`top`/`bottom` set):** `every="1d"` (auto-lifted to `base_tf` when `base_tf > 1d`; `"base"` evaluates every bar; `anchor` defaults to Monday `1970-01-05` UTC for `7d`/`1w` multiples), `max_stale="1d"` (`None` when unranked; pass `max_stale=None` to opt out).
- **Phase 1 (reconstitution):** candidates must satisfy `min_age`, `where`, `isfinite(by)`, base-TF freshness, and non-ffilled activity on every HTF referenced in `by`. Underfill (`eligible < min_size`) emits all-`False` without advancing the latched bucket, preserving `prev_latched` for `buffer` hysteresis.
- **Phase 2 (mid-cycle liveness):** breaching `max_stale` or `ffill_limit` triggers immediate delisting flattens (`diagnose()["universe_drop_exits"]`): Mode B closes open legs before the `every=` check; Mode A cancels resting entries (freeing `max_slots`) and closes open positions when stale or `on_drop="exit"`.
- **Staleness controls:** `ffill_limit` accepts `int` bars or wall duration (`"1h"`, `"30m"`). Mode B `stale_position="flatten"|"hold"` (default `"flatten"`) propagates across `run`, `sweep`, `paper`, `live`, `verify_parity`, and Layer-2 validators.

## Multi-Sleeve & Templates

- **Multi-sleeve:** compose mixed-timeframe models with `nt.CausalBarRollup`, `nt.SleeveSpec`, `nt.CompositePortfolioModel`, and `nt.EwmaVolTargetAllocator` (see `docs/3.2-pit-universe-and-portfolio-models.md`).
- **`@nt.strategy`:** annotate parameters with `nt.Range(start, stop, step)` (`stop` is inclusive) or `nt.Choice(*opts)`. Pass the template directly to `nt.sweep`, `nt.mcpt`, or `nt.walk_forward`.
