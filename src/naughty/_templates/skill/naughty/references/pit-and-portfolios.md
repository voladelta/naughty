# Point-in-time universes and portfolios

## Two-Phase PIT `nt.Universe` & Mode B

- **Ranked defaults (`top`/`bottom` set):** `every="1d"` (auto-lifted to `base_tf` when `base_tf > 1d`; `"base"` evaluates every bar; `anchor` defaults to Monday `1970-01-05` UTC for `7d`/`1w` multiples), `max_stale="1d"` (`None` when unranked; pass `max_stale=None` to opt out).
- **Phase 1 (reconstitution):** candidates must satisfy `min_age`, `where`, `isfinite(by)`, base-TF freshness, and non-ffilled activity on every HTF referenced in `by`. Underfill (`eligible < min_size`) emits all-`False` without advancing the latched bucket, preserving `prev_latched` for `buffer` hysteresis.
- **Phase 2 (mid-cycle liveness):** in Mode B, breaching `max_stale` (or `ffill_limit` when `stale_position="flatten"`, the default) closes open legs before the `every=` check (`diagnose()["universe_drop_exits"]`). In Mode A, `max_stale` cancels resting entries (freeing `max_slots`) and blocks new entries, but under default `on_drop="hold"` leaves `OPEN_PROTECTED` positions open unless `on_drop="exit"` is set; only `ffill_limit` expiry (`stale_expired`) unconditionally closes open positions.
- **Staleness controls:** `ffill_limit` accepts `int` bars or wall duration (`"1h"`, `"30m"`); `active_age()` advances across forward-filled bars within `ffill_limit` before resetting to `0` on missing/non-finite bars. **`stale_position="hold"` is Mode B only:** it suppresses flattening on `ffill_limit` expiry while `max_stale` independently forces a flatten (default `"flatten"` is accepted across `run`, `sweep`, `paper`, `live`, `verify_parity`, and Layer-2 validators, but Mode A ignores `stale_position` and always flattens on `ffill_limit` expiry).

- **Multi-sleeve:** compose mixed-timeframe models with `nt.CausalBarRollup`, `nt.SleeveSpec`, `nt.CompositePortfolioModel`, and `nt.EwmaVolTargetAllocator` (see `docs/3.2-pit-universe-and-portfolio-models.md`). When `paused`, `CompositePortfolioModel` clamps final aggregated `net_weights` toward zero relative to the previous target and invalidates cached weights. A target reduced from 50% to 40% still permits buying from an actual 10% exposure. Check holdings and use execution halt controls when trading must stop. For persistence, v2 `load_state` requires `net_weights`, `paused`, and `alloc_prev_close_ts` when an allocator is attached (no pre-v2 fallback).

## Bind and verify the pool

Use `nt.listing_age()` or `min_age` for gap-immune seasoning. `nt.stale_bars()` counts consecutive forward-fills. Compare candidate, eligible, latched and held counts across a reconstitution and a data gap. Inspect with the actual `instruments=` map including references, marking data-only aliases with `reference_only=`. A direct `symbol=` binding takes precedence over exclusions and `reference_only=`. Fixed dictionary weights keep legs tradable even if marked `reference_only=`, but an explicit universe exclusion of a weighted leg raises `InvalidExprError`. Remove conflicting legs or bindings and verify both the inspected and compiled tradable sets before running.

Mode B uses weights for sizing. Keep dictionary legs fully symbol-bound and free of cross-sectional operators. Use vector weights for a ranked pool. Emergency stops support `pct=` or `offset=`, with a reference and cooldown. Keep Mode A targets, scale-outs, trailing stops and hold limits out of Mode B.

See [PIT momentum](../examples/pit_momentum.py), [pair weights](../examples/mode_b.py) and [stage masks](dsl-and-streams.md).
