# Point-in-time universes and portfolios

## Two-Phase PIT `nt.Universe` & Mode B

- **Ranked defaults (`top`/`bottom` set):** `every="1d"` (auto-lifted to `base_tf` when `base_tf > 1d`; `"base"` evaluates every bar; `anchor` defaults to Monday `1970-01-05` UTC for `7d`/`1w` multiples), `max_stale="1d"` (`None` when unranked; pass `max_stale=None` to opt out).
- **Phase 1 (reconstitution):** apply the configured `min_age`, `where` and finite `by` checks. Without higher timeframes in `by`, the base bar must be active and fresh. With higher timeframes in `by`, each of those timeframes must be active and fresh, while the base bar can be forward-filled within the liveness limits. Underfill (`eligible < min_size`) emits all-`False` without advancing the latched bucket, preserving `prev_latched` for `buffer` hysteresis.
- **Phase 2 (mid-cycle liveness):** in Mode B, breaching `max_stale` (or `ffill_limit` when `stale_position="flatten"`, the default) requests reduce-only closes for open legs before the `every=` check (`diagnose()["universe_drop_exits"]`). In Mode A, `max_stale` cancels resting entries (freeing `max_slots`) and blocks new entries, but under default `on_drop="hold"` leaves `OPEN_PROTECTED` positions open unless `on_drop="exit"` is set; only `ffill_limit` expiry (`stale_expired`) triggers a close request regardless of `on_drop`.
- **Staleness controls:** `ffill_limit` accepts `int` bars or wall duration (`"1h"`, `"30m"`); `active_age()` advances across forward-filled bars within `ffill_limit` before resetting to `0` on missing/non-finite bars. With `missing_bar="skip"`, gaps advance the missing streak for `max_stale` but do not trigger `ffill_limit` expiry. **`stale_position="hold"` affects Mode B only** and suppresses flattening on `ffill_limit` expiry while `max_stale` independently forces a flatten (default `"flatten"` is accepted across `run`, `sweep`, `paper`, `live`, `verify_parity`, and Layer-2 validators, but Mode A ignores `stale_position` and requests a close on `ffill_limit` expiry).

- **Multi-sleeve:** compose mixed-timeframe models with `nt.CausalBarRollup`, `nt.SleeveSpec`, `nt.CompositePortfolioModel`, and `nt.EwmaVolTargetAllocator` (see `docs/3.2-pit-universe-and-portfolio-models.md`). When `paused`, `CompositePortfolioModel` clamps final aggregated `net_weights` toward zero relative to the previous target and invalidates cached weights. A target reduced from 50% to 40% still permits buying from an actual 10% exposure. Check holdings and use execution halt controls when trading must stop. For persistence, v2 `load_state` requires `net_weights`, `paused`, and `alloc_prev_close_ts` when an allocator is attached (no pre-v2 fallback). Avoid stacking `EwmaVolTargetAllocator` on top of continuous forecast-sized sleeves without bounding leverage, or it can lever weak-forecast periods back up and undo conviction sizing. With continuous weights, pair `rel_drift` with a positive absolute `drift` floor so the deadband does not collapse near zero targets.

## Bind and verify the pool

Use `nt.listing_age()` for elapsed days since the first finite bar. Wall-time `min_age="30d"` includes gaps. Bar-count `min_age=30` requires 30 valid base bars, skipping forward-fills and retaining the count across gaps. `nt.stale_bars()` counts consecutive forward-fills and returns `NaN` for absent or expired bars. Compare candidate, eligible, latched and held counts across a reconstitution and a data gap. Inspect with the actual `instruments=` map including references, marking data-only aliases with `reference_only=`. A direct `symbol=` binding takes precedence over exclusions and `reference_only=`. Fixed dictionary weights keep legs tradable even if marked `reference_only=`, but an explicit universe exclusion of a weighted leg raises `InvalidExprError`. Remove conflicting legs or bindings and verify both the inspected and compiled tradable sets before running.

Mode B uses weights for sizing. Keep dictionary legs fully symbol-bound and free of cross-sectional operators. Use vector weights for a ranked pool. Fixed dictionary legs bypass the universe membership check at rebalance, though stale-position checks still apply. Emergency stops support `pct=` or `offset=`, with a reference and cooldown. Keep Mode A targets, scale-outs, trailing stops and hold limits out of Mode B.

See [PIT momentum](../examples/pit_momentum.py), [pair weights](../examples/mode_b.py) and [stage masks](dsl-and-streams.md).

## Stateful portfolio research

Run the [offline reserve example](../examples/stateful_portfolio.py) with
`uv run python .agents/skills/naughty/examples/stateful_portfolio.py`.
It fits the next risk budget from each completed 20-bar fold, preserves
the equity high-water mark and moves from actual share inventory toward
a reduced or restored target. A separate reserve leg leaves 10% target
cash before costs. Verify realized cash after fills, fees and rounding.

Use a continuous account to carry positions and cash across development
folds. Model checkpoints preserve the decision state only. Restoring
a model into a flat account changes the experiment. The example uses
aligned daily synthetic data and a fixed refit schedule. In a campaign
align refits to the intended dates including warmup, check availability,
and preserve the separate flat start at holdout. Reconcile Mode B fills
and independently replay target weights before interpreting results.
