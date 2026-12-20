# Strategy authoring

See `docs/3.1-strategy-builder-and-specs.md` and `docs/3.3-strategy-plan-and-static-inspection.md`.

## Mode A Constraints

By default, closing a position locks its side until its entry signal is false on a flat evaluation after the close callback. A resting exit can fill before that same bar’s evaluation. The lock also clears if the opposite side enters. See [re-entry and signal replay](execution-semantics.md#replaying-market-entries).

- **Mode A `Order.limit(pct=0.01, post_only=True)`** auto-sets `plan.min_resolution == "tick"` when `resolution="auto"` (fails `inspect()` if attached adapters lack tick support); Mode B `Order.post_only()` / `Order.limit_chase(post_only=True)` do not.
- **`Order.limit(at=..., dynamic=True)`** requires `at=` and `sl_anchor="fill_price"` (the default). Pass `modify_deadband_bps=` / `modify_qty_deadband_pct=` to skip tiny live equity-tick amends and preserve queue priority.
- **`.entry_conflict("oco")`** submits paired resting OCO straddles when both sides fire on a flat bar; requires non-market orders on both sides and `sl_anchor="fill_price"`.
- **`.long_limit_ladder(*levels)`** supports 2–5 absolute bid levels for single-symbol Mode A backtests only: long-only market trigger with `exit=False`, `size(pct_equity=...)`, shared reduce-only `take_profit(at=..., dynamic=True)` only, no SL/trailing/scale-out/max-hold/session-flatten, `.entry_conflict("skip")`, and no `rank_by`/`max_slots`/`Universe.where`. Sizing applies to each level. Check `levels × pct_equity` against the effective gross cap before running. Three levels at 0.2 target 60% combined. Three at 0.4 exceed a 1× cap and may yield no fills even after a clean inspection.
- **`.size(risk_pct=...)`** requires a shared or per-active-side `.stop_loss`. Pairing `max_slots` with multi-symbol, cross-sectional, or ranked `Universe` strategies requires `rank_by=`.
- **Protection at entry.** A nonfinite dynamic stop can allow entry without a resting stop, even with `arm_on_close=False`. With `risk_pct` sizing, the missing stop prevents sizing and skips entry. A finite stop on the wrong side of the entry reference also skips entry. A configured take-profit must resolve to a valid level at entry even when dynamic. If protection is required, gate entry on a finite, correctly positioned level and test warmup, missing inputs and gaps. Check the actual bracket after fills.
- **Dynamic stops vs take-profit:** both `.stop_loss(..., dynamic=True)` and `.take_profit(..., dynamic=True)` evaluate bar-close triggers first (SL before TP, emitting market closes) and only amend resting orders if neither triggered. `.stop_loss(..., dynamic=True)` is Mode A + `sl_anchor="fill_price"` only, incompatible with `.scale_out`, and uniquely supports `arm_on_close=True` which delays both protective orders until the first eligible close evaluation after the fill. A market entry filled after the close decision can remain unprotected through the entire next bar. During deferral, a nonfinite stop keeps both resting orders unplaced. Without deferral, a valid TP can rest independently. A later nonfinite stop reading leaves an existing resting stop in place. Verify actual order activation against intrabar highs and lows. `.take_profit(..., dynamic=True)` works with `.scale_out` and `sl_anchor="limit_price"`.
- **`nt.hold(...)` as Mode A entry root:** with default `reenter="on_reset"`, `nt.hold` does not auto-reset on SL/TP exits. In Mode B, `session_flatten` initializes via `ts_event - 1` and blocks fresh entries/rebalances on the bell bar even when all legs are already flat.

## Templates

- **`@nt.strategy`:** import `Annotated` from `typing`. Write `n: Annotated[int, nt.Range(1, 3)] = 2` (inclusive stop) or `n: Annotated[int, nt.Choice(1, 2, 3)] = 2`. A bare domain annotation can silently use only the default. Verify that `list(template.expand_grid())` contains the expected cells. Pass the template directly to `nt.sweep`, `nt.mcpt`, or `nt.walk_forward`.

## Prices and sizing

Use explicit `pct=`, `offset=` or `at=` for limit and stop orders and Mode A stops and targets. Choose shared or directional (`long_*`/`short_*` or `long=`/`short=`) arguments separately. Trailing stops accept only percentages or offsets. Offsets including `be_offset`, `stop_slip_offset` and `spread` use quote points (whereas `Fees.max_spread_bps` is in bps). `allocated_capital` and `*_usd` use USD. `nt.bps(1.0)` is 0.0001.

For multi-symbol, ranked or cross-sectional slot competition supply `rank_by=` with `max_slots`. Check [execution semantics](execution-semantics.md) before interpreting fills.

See [scale-out](../examples/mode_a.py), [OCO breakout](../examples/session_oco.py), [post-only](../examples/post_only.py) or [cross-venue template](../examples/cross_venue.py).
