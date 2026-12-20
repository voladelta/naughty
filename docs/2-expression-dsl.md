# Expression DSL

A strategy expression describes a calculation to run at each bar close. You can build it before loading data. For example, this rule enters on an upward crossover when the bar is fresh and the funding rate is below four basis points.

```python
import naughty as nt

fast = nt.close.ema(10)
slow = nt.close.ema(30)
enter = nt.all_of(
    fast.crosses_above(slow),
    nt.stale_bars() == 0,
    nt.funding < nt.bps(4),
)
exit_signal = fast.crosses_below(slow)
strategy = nt.Strategy("trend").long(enter=enter, exit=exit_signal).size(qty=1)

assert enter.required_streams() == frozenset({"funding"})
```

`nt.bps(4)` returns the ratio `0.0004`. The data source must supply a compatible [funding stream](./2.5-market-data-streams-and-funding.md). Removing that condition leaves an OHLCV-only signal.

## Combine signals

Prices, volumes, rates and indicator values are `Expr[float]`. Comparisons produce `Expr[bool]`. Use `nt.all_of`, `nt.any_of` and `nt.not_` or parenthesized comparisons such as `(fast > slow) & (nt.volume > 0)`. Python's `and`, `or`, `not`, chained comparisons and `if enter:` ask for an immediate truth value and raise `TypeError`.

| Goal | Expression | Behavior |
| --- | --- | --- |
| Test a level | `fast > slow` | True on every bar above the level |
| Detect the transition | `fast.crosses_above(slow)` | Requires a previous observation and a move from at or below to above |
| Look back | `nt.high.lag(1)` | Previous evaluation bar |
| Choose a value | `nt.when(fast > slow, 1.0).otherwise(0.0)` | First matching branch wins. End the chain with a fallback |
| Convert a flag | `enter.as_float()` | One for true, zero for false |
| Remember a regime | `nt.hold(enter, exit_signal)` | Starts false. Exit wins simultaneous signals by default |
| Limit repeats | `enter.cooldown(3)` | A trigger at step 10 suppresses steps 11 and 12 |
| Capture a price | `nt.close.value_when(enter, reset=exit_signal)` | Holds the last finite signal close, initially NaN |

These expressions track signal state. Orders, fills and actual positions belong to the [execution engine](./4-compiler-and-execution-engine.md).

## Choose symbol and timeframe

An unbound leaf such as `nt.close` follows the symbol being evaluated. Use `nt.close["BTC"]` for a fixed alias or `.on("BTC")` to bind all unbound leaves in a calculation. For example, `(nt.close / nt.close["BTC"]).on("ETH")` gives ETH divided by BTC. The strategy must provide both aliases.

On a 15-minute execution grid, `nt.close.ema(10).tf("4h")` computes the EMA on completed four-hour bars. Moving the call to `nt.close.tf("4h").ema(10)` runs the EMA on the execution grid using the bridged close. The same distinction applies to `.lag()`. Nested timeframe wrappers and finer-than-execution timeframes are rejected.

## Next steps

- [Expression validation and errors](./2.1-expression-ast-validation-and-errors.md) explains type rules, symbol binding and shared computations.
- [Session clocks](./2.2-session-clocks-and-time-handling.md) covers local time, opening ranges and session exits.
- [Technical indicators](./2.3-technical-indicators-ta.md) covers rolling calculations and custom indicators.
- [Cross-sectional operators](./2.4-cross-sectional-operators-cs.md) compares symbols and constructs portfolio weights.
- [Strategy authoring](./3-strategy-authoring.md) connects signals to trading rules.
