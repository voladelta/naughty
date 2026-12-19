# Point-in-time universes and portfolios

## Two-Phase PIT `nt.Universe` & Mode B

- **Ranked defaults (`top`/`bottom` set):** `every="1d"` (auto-lifted to `base_tf` when `base_tf > 1d`; `"base"` evaluates every bar; `anchor` defaults to Monday `1970-01-05` UTC for `7d`/`1w` multiples), `max_stale="1d"` (`None` when unranked; pass `max_stale=None` to opt out).
- **Phase 1 (reconstitution):** candidates must satisfy `min_age`, `where`, `isfinite(by)`, base-TF freshness, and non-ffilled activity on every HTF referenced in `by`. Underfill (`eligible < min_size`) emits all-`False` without advancing the latched bucket, preserving `prev_latched` for `buffer` hysteresis.
- **Phase 2 (mid-cycle liveness):** breaching `max_stale` (or `ffill_limit`, unless Mode B sets `stale_position="hold"`) triggers immediate delisting flattens (`diagnose()["universe_drop_exits"]`): Mode B closes open legs before the `every=` check; Mode A cancels resting entries (freeing `max_slots`) and closes open positions when stale or `on_drop="exit"`.
- **Staleness controls:** `ffill_limit` accepts `int` bars or wall duration (`"1h"`, `"30m"`); `active_age()` advances across forward-filled bars within `ffill_limit` before resetting to `0` on missing/non-finite bars. In Mode B, `stale_position="hold"` suppresses flattening on `ffill_limit` expiry while `max_stale` independently forces a flatten (default `"flatten"` propagates across `run`, `sweep`, `paper`, `live`, `verify_parity`, and Layer-2 validators).

- **Multi-sleeve:** compose mixed-timeframe models with `nt.CausalBarRollup`, `nt.SleeveSpec`, `nt.CompositePortfolioModel`, and `nt.EwmaVolTargetAllocator` (see `docs/3.2-pit-universe-and-portfolio-models.md`).

## Bind and verify the pool

Use `nt.listing_age()` or `min_age` for gap-immune seasoning. `nt.stale_bars()` counts consecutive forward-fills. Compare candidate, eligible, latched and held counts across a reconstitution and a data gap. Inspect with the actual `instruments=` map including references, marking data-only aliases with `reference_only=`. Verify that exclusions and reference symbols are absent from traded lanes.

Mode B uses weights for sizing. Keep dictionary legs fully symbol-bound and free of cross-sectional operators. Use vector weights for a ranked pool. Emergency stops support `pct=` or `offset=`, with a reference and cooldown. Keep Mode A targets, scale-outs, trailing stops and hold limits out of Mode B.

See [PIT momentum](../examples/pit_momentum.py), [pair weights](../examples/mode_b.py) and [stage masks](dsl-and-streams.md).
