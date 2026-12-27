# Validation and Robustness

Choose the test by what needs to vary. [Statistical tests](7.1-layer-1-statistical-tests.md) use saved returns or trades. [Engine validators](7.2-layer-2-engine-validators.md) rerun the strategy on different data, time windows or costs.

| Question | Start with |
| --- | --- |
| How uncertain is the Sharpe estimate? | `result.psr()`, `result.bootstrap()` |
| How much do trade order or a few large wins matter? | `result.trade_mc()`, `result.stability()` |
| How much did searching the grid help? | `grid.dsr()`, `grid.rademacher()`, `grid.pbo()` |
| Is the winning parameter choice isolated? | `grid.plateau()` |
| Could the same search succeed on shuffled bars? | `nt.mcpt(template, ...)` |
| Does the selection rule work on later periods? | `nt.walk_forward(template, ...)` |
| How sensitive is one strategy to higher costs? | `nt.stress_test(strategy, ...)` |
| How much Sharpe do execution costs consume? | `costs.cost_drag()`, `nt.cost_drag(gross, net)` |

## Evaluate a search

Continue the [local example](6-backtesting-and-results.md) with its four candidates. Use the full grid for the selection adjustment. Passing the template to walk-forward lets each fold select its own settings using only that fold's training data.

```python
winner = grid.best("sharpe")
print(winner.params)
print(grid.dsr(seed=7).dsr)
print(grid.pbo(n_partitions=8, seed=7).pbo)

folds = nt.walk_forward(crossover, **inputs, n_splits=3, warmup_bars=35, max_workers=1)
print(folds.to_polars())
print(folds.oos_equity_curve().tail())

costs = nt.stress_test(crossover(**winner.params), **inputs)
print(costs.to_polars())
```

The cost test above evaluates the full-sample winner. Its results describe sensitivity on that sample. For an independent check, reserve a later period before choosing the rules, hyperparameters or cost assumptions. Repeatedly changing the strategy after looking at that period makes it part of the search.

See [public validation exports](../src/naughty/validation/__init__.py) and [validation tests](../tests/test_validation.py).
