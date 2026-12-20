# Strategy authoring

See `docs/3.1-strategy-builder-and-specs.md` and `docs/3.3-strategy-plan-and-static-inspection.md`.

## Mode A Constraints

By default, closing a position locks its side until its entry signal is false on a later flat bar or the opposite side enters. See [re-entry and signal replay](execution-semantics.md#replaying-market-entries).

- **Mode A `Order.limit(pct=0.01, post_only=True)`** auto-sets `plan.min_resolution == "tick"` when `resolution="auto"` (fails `inspect()` if attached adapters lack tick support); Mode B `Order.post_only()` / `Order.limit_chase(post_only=True)` do not.
- **`Order.limit(at=..., dynamic=True)`** requires `at=` and `sl_anchor="fill_price"` (the default). Pass `modify_deadband_bps=` / `modify_qty_deadband_pct=` to skip tiny live equity-tick amends and preserve queue priority.
- **`.entry_conflict("oco")`** submits paired resting OCO straddles when both sides fire on a flat bar; requires non-market orders on both sides and `sl_anchor="fill_price"`.
- **`.long_limit_ladder(*levels)`** supports 2–5 absolute bid levels for single-symbol Mode A backtests only: long-only market trigger with `exit=False`, `size(pct_equity=...)`, shared reduce-only `take_profit(at=..., dynamic=True)` only, no SL/trailing/scale-out/max-hold/session-flatten, `entry_conflict="skip"`, and no `rank_by`/`max_slots`/`Universe.where`.
- **`.size(risk_pct=...)`** requires a shared or per-active-side `.stop_loss`. Pairing `max_slots` with multi-symbol, cross-sectional, or ranked `Universe` strategies requires `rank_by=`.
- **Dynamic stops vs take-profit:** both `.stop_loss(..., dynamic=True)` and `.take_profit(..., dynamic=True)` evaluate bar-close triggers first (SL before TP, emitting market closes) and only amend resting orders if neither triggered. `.stop_loss(..., dynamic=True)` is Mode A + `sl_anchor="fill_price"` only, incompatible with `.scale_out`, and uniquely supports `arm_on_close=True` (defers both SL and TP bracket placement until fill-bar close; if the dynamic stop evaluates non-finite at close, TP also stays unplaced). `.take_profit(..., dynamic=True)` works with `.scale_out` and `sl_anchor="limit_price"`.
- **`nt.hold(...)` as Mode A entry root:** with default `reenter="on_reset"`, `nt.hold` does not auto-reset on SL/TP exits. In Mode B, `session_flatten` initializes via `ts_event - 1` and blocks fresh entries/rebalances on the bell bar even when all legs are already flat.

## Templates

- **`@nt.strategy`:** annotate parameters with `nt.Range(start, stop, step)` (`stop` is inclusive) or `nt.Choice(*opts)`. Pass the template directly to `nt.sweep`, `nt.mcpt`, or `nt.walk_forward`.

## Prices and sizing

Use explicit `pct=`, `offset=` or `at=` for limit and stop orders and Mode A stops and targets. Choose shared or directional (`long_*`/`short_*` or `long=`/`short=`) arguments separately. Trailing stops accept only percentages or offsets. Offsets including `be_offset`, `stop_slip_offset` and `spread` use quote points (whereas `Fees.max_spread_bps` is in bps). `allocated_capital` and `*_usd` use USD. `nt.bps(1.0)` is 0.0001.

For multi-symbol, ranked or cross-sectional slot competition supply `rank_by=` with `max_slots`. Check [execution semantics](execution-semantics.md) before interpreting fills.

See [scale-out](../examples/mode_a.py), [OCO breakout](../examples/session_oco.py), [post-only](../examples/post_only.py) or [cross-venue template](../examples/cross_venue.py).
