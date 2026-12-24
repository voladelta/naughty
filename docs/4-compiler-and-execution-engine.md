# Compiler and Execution Engine

[compile_strategy](../src/naughty/compiler/strategy.py) binds a declarative strategy to instruments and a base timeframe. It returns a NautilusTrader strategy that the backtest engine, paper node and live node can run. The compiler turns expression dependencies into an ordered sequence of operations called a **tape**. The order management system (OMS) consumes tape values and responds to subsequent order and position events.

## From bar to order

1. The runtime identifies the feed by bar type and groups bars that close together. Backtests can replay a precomputed schedule.
2. Streaming evaluation advances coincident higher timeframes first, then the base timeframe. A higher-timeframe update alone does not trigger a trading decision.
3. At a base step the runtime updates the portfolio model and watched values. When orders are enabled it checks risk and evaluates the strategy's execution mode.
4. The executor converts desired trades to venue quantities and submits orders. Fills, rejections and cancellations update the state used by later steps. A submitted order is still pending until the engine reports the outcome.

## Where to look

| Question | Guide | Implementation |
| --- | --- | --- |
| How do I inspect a running strategy? | [Runtime](./4.1-naughty-strategy-runtime.md) | [Runner protocols](../src/naughty/compiler/protocol.py) |
| Which prices and signals were available at this timestamp? | [Tapes, precompute, hydration and valuation](./4.1.1-tapes-precompute-hydration-and-valuation.md) | [Tape](../src/naughty/compiler/tape.py), [barrier](../src/naughty/compiler/barrier.py) |
| What survives a restart? | [Checkpoints](./4.1.2-checkpointing-and-state-persistence.md) | [Persistence](../src/naughty/compiler/persistence.py) |
| How does a strategy enter, protect and exit a discrete trade? | [Mode A](./4.2-order-management-mode-a-executor.md) | [Lifecycle](../src/naughty/compiler/lifecycle.py), [executor](../src/naughty/compiler/oms_mode_a.py) |
| How do fills change resting orders? | [Mode C](./3.5-position-policy-dsl.md) | [PolicyStrategy](../src/naughty/compiler/policy.py) |
| How does a portfolio reach its target weights? | [Mode B](./4.3-order-management-mode-b-executor-and-rebalancer.md) | [Rebalancer](../src/naughty/compiler/rebalancer.py), [executor](../src/naughty/compiler/oms_mode_b.py) |
| Why was an order blocked? | [Risk guards and invariants](./4.4-risk-guards-and-oms-invariants.md) | [Risk](../src/naughty/compiler/risk.py), [invariants](../src/naughty/compiler/invariants.py) |
| How does order size change with the instrument? | [Quantization](./4.5-instrument-primitives-and-quantization.md) | [Primitives](../src/naughty/compiler/_primitives.py) |

The [compiler package](../src/naughty/compiler/__init__.py) lists its public exports. For end-to-end runs see [backtesting](./6-backtesting-and-results.md) and [live and paper trading](./8-live-and-paper-trading.md).
