# Strategy Authoring

Use `nt.Strategy` to describe a trading rule. Builder calls return new values, so keep the result of each chain. You can reuse a base strategy to compare different exits or sizing policies.

## Choose an execution mode

**Mode A** opens and closes discrete trades. Supply at least one side and a sizing rule. This example compares two exits without changing the original signal.

```python
import naughty as nt

average = nt.close.sma(20)
trend = (
    nt.Strategy("trend")
    .long(enter=nt.close > average, exit=nt.close < average)
    .size(pct_equity=0.25)
    .watch(average=average)
)
protected = trend.named("trend_with_stop").stop_loss(pct=0.02)
print(protected.inspect(timeframe="1h", symbol="BTC"))
```

**Mode B** rebalances to signed fractions of equity. Supply the target through `.weights()`. A mapping works for a fixed basket, an expression for a changing pool, and a portfolio model for stateful allocation.

```python
import naughty as nt

pair = nt.Strategy("pair").weights({"BTC": 0.5, "ETH": -0.5}, every="4h")
plan = pair.inspect(
    timeframe="1h",
    instruments={"BTC": "BTCUSDT-PERP.BINANCE", "ETH": "ETHUSDT-PERP.BINANCE"},
)
assert set(plan.tradable_symbols) == {"BTC", "ETH"}
```

The pair has a gross target of 100% and a net target of zero. The hourly execution clock and four-hour rebalance schedule serve different purposes. Both strategies can use the same expression language, but combining `.long()` or `.short()` with `.weights()` fails inspection.

**[Mode C](./3.5-position-policy-dsl.md)** manages a single long position. Pass an `nt.policy.order_plan(...)` to `.policy()` when fills affect the next order price or quantity. The plan declares state updates and order intents.

## From a rule to a run

1. [Choose order, sizing and risk rules](./3.1-strategy-builder-and-specs.md). Keep percentages in fractional units.
2. [Define universe membership](./3.2-pit-universe-and-portfolio-models.md) if eligibility changes over time.
3. [Inspect the plan](./3.3-strategy-plan-and-static-inspection.md) with the intended timeframe, instruments and data-only references. Check warmup and required streams before fetching data.
4. [Backtest](./6-backtesting-and-results.md) the strategy. For a direct Nautilus integration, use [compilation](./4-compiler-and-execution-engine.md).
5. [Parameterize the builder](./3.4-parameterized-templates.md) to compare variants with the same data and execution assumptions.

The public authoring types are exported from [naughty.strategy](../src/naughty/strategy/__init__.py). See the [behavioral tests](../tests/test_behavior_strategy_dsl.py) for valid combinations and expected failures.
