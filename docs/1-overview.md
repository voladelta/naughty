# Overview

A strategy describes decisions. The runner supplies historical data and a simulated
venue, while the live node supplies subscriptions, account state and execution.
Keep the strategy definition separate from either launch path so you can test the
same decisions under both.

## From an idea to an execution plan

1. **Choose the output.** For entries, exits and protective orders on individual
   instruments, use [Mode A](4.2-order-management-mode-a-executor.md).
   For a vector of portfolio weights, use [Mode B](4.3-order-management-mode-b-executor-and-rebalancer.md).
   For one long position managed from bar and fill events, use [Mode C](3.5-position-policy-dsl.md).
   In Modes A and B a [point-in-time universe](3.2-pit-universe-and-portfolio-models.md) can restrict
   which symbols participate as the historical pool changes.
2. **Declare the inputs.** Combine [expressions](2-expression-dsl.md) with the
   [strategy builder](3.1-strategy-builder-and-specs.md). A reference such as
   `close["BTC"]` creates a data dependency. Include it in the dataset even if
   you never trade BTC.
3. **Inspect before running.** Check [StrategyPlan](3.3-strategy-plan-and-static-inspection.md)
   for required streams, timeframes, warmup, symbol bindings and warnings. A valid
   plan cannot detect a mislabeled timestamp or missing history in a file it has
   never read. Audit the [data](5-data-adapters.md) separately.
4. **Replay the strategy.** Use [backtests](6-backtesting-and-results.md) to
   check fills, fees, funding and diagnostics. Compare a small hand-checked
   interval before launching a [parameter sweep](6.3-parameter-sweeps.md).
   Record how many configurations influenced the choice.
5. **Challenge the result.** Review [statistical and engine tests](7-validation-and-robustness.md),
   then check [parity](8.6-signal-feed-and-backtest-live-parity.md) on representative
   inputs. A replay cannot reproduce venue latency or guarantee identical fills.
6. **Prepare operations.** Test [paper trading](8-live-and-paper-trading.md),
   [risk limits](4.4-risk-guards-and-oms-invariants.md) and restart recovery
   before using real credentials.

Try the [starter project](1.1-getting-started-and-cli.md) or follow the
[package map](1.2-package-layout-and-public-api.md) into the implementation.
