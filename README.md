# naughty

Build a trading strategy in Python, inspect its data requirements and run it through
[NautilusTrader](https://github.com/nautechsystems/nautilus_trader) v2.
The same strategy definition can drive historical tests, parameter sweeps, paper sessions
and live execution. The [companion skill](.agents/skills/naughty/SKILL.md) gives coding
agents examples, data checks and a research journal.

## Run an offline backtest

From this checkout, use [uv](https://docs.astral.sh/uv/) with Python 3.15 or newer.
The first sync downloads the locked dependencies, including the NautilusTrader prerelease.

```bash
uv sync --locked
uv run naughty run dry .agents/skills/naughty/examples/minimal_offline.py --json
uv run naughty backtest .agents/skills/naughty/examples/minimal_offline.py --diagnose --tearsheet trend.html
```

The [example](.agents/skills/naughty/examples/minimal_offline.py) generates 360 hourly
bars locally. Check the plan for the expected symbol, warmup and streams, then open
`trend.html` to review trades and equity. Synthetic prices only test the mechanics.

## Create a strategy project

From the checkout, create a sibling directory with a starter strategy, `AGENTS.md`
and the skill bundle. Point the new project at this checkout to use the same source.

```bash
repo="$PWD"
uv run naughty init ../my-quant-project
cd ../my-quant-project
uv add --editable "$repo"
uv run naughty backtest strategies/ema_cross.py --validate --tearsheet ema.html
uv run naughty sweep strategies/ema_cross.py --where 'fast < slow' --export sweep.csv
uv run naughty validate strategies/ema_cross.py --json
```

The starter builds its own 720 hourly bars. Use the [CLI guide](docs/1.1-getting-started-and-cli.md)
to replace them with historical data and set fees before interpreting the results.

## Inspect a strategy in Python

```python
import naughty as nt
from naughty.ta import close, ema

fast, slow = ema(close, 12), ema(close, 26)
strategy = (
    nt.Strategy("ema_cross")
    .long(
        enter=nt.all_of(fast.lag(1) <= slow.lag(1), fast > slow),
        exit=fast < slow,
    )
    .size(pct_equity=0.25)
    .stop_loss(pct=0.02)
)
plan = strategy.inspect(timeframe="1h", symbol="BTC")
print(plan.traded_symbols, plan.warmup_by_tf, plan.warnings)
```

This [Mode A](.agents/skills/naughty/examples/mode_a.py) strategy enters on a crossover
and sizes each trade at 25% of equity. For portfolio targets, start with
[Mode B](.agents/skills/naughty/examples/mode_b.py) or the
[point-in-time universe](.agents/skills/naughty/examples/pit_momentum.py) example.
Inspection checks the declared plan. You still need to verify the timestamps, coverage
and availability of the actual inputs.

Before connecting to an exchange, review [validation and parity](.agents/skills/naughty/examples/validation.py),
[paper account recovery](docs/4.1.2-checkpointing-and-state-persistence.md#paper-account-restarts)
and [live operations](docs/8-live-and-paper-trading.md). Paper mode uses live feeds.
Live orders can put real capital at risk.

## Documentation

Browse the [documentation index](./docs/README.md) by topic.

| Section | Covers |
| --- | --- |
| [1. Foundations](./docs/1-overview.md) | Overview, CLI reference, package layout, causality, Mode A vs Mode B |
| [2. Expression DSL](./docs/2-expression-dsl.md) | AST nodes, session clocks, `naughty.ta`, `.cs.*` operators, aux streams & funding |
| [3. Strategy Authoring](./docs/3-strategy-authoring.md) | `Strategy` builder, PIT `Universe`, multi-sleeve portfolios, `StrategyPlan`, `@nt.strategy` |
| [4. Compiler & Execution Engine](./docs/4-compiler-and-execution-engine.md) | `NaughtyStrategy` runtime, tapes, checkpointing, Mode A/B OMS, risk guards & invariants |
| [5. Data Adapters](./docs/5-data-adapters.md) | Base infrastructure, Hyperliquid, Binance Vision, 0xArchive, TradFi reference feeds |
| [6. Backtesting & Results](./docs/6-backtesting-and-results.md) | Data prep, sessions, metrics, tearsheets, parallel sweeps |
| [7. Validation & Robustness](./docs/7-validation-and-robustness.md) | Layer-1 stats (PSR, DSR, bootstrap, PBO) and Layer-2 validators (MCPT, WFA, stress) |
| [8. Live & Paper Trading](./docs/8-live-and-paper-trading.md) | LiveNode, aux bridge, state/locks/control, SQLite WAL ledger, systemd/ops, `trade-gw` signal feed, parity |
| [9. Development & Tooling](./docs/9-development-testing-and-tooling.md) | Build, static analysis, test suite organization, agent skill & templates |
| [10. Glossary](./docs/10-glossary.md) | Definitions and source references |

## Before 1.0

We support only the current API and saved formats. When changing a contract, update callers, tests, and documentation together. Remove obsolete readers and aliases. Reject incompatible state and rebuild outdated caches from source.

Live and paper runs use [ledger schema 4](./docs/8.4-ledger-funding-attribution-and-watchdog.md) and [strategy checkpoints version 2](./docs/8.3-state-directory-locking-and-control-requests.md). Keep prior run directories for reference and use a fresh state directory for new runs. A fresh directory does not restore open orders or positions from a previous checkpoint.

## Verification

```bash
uv run ruff format --check . && uv run ruff check . && uv run ty check && uv run pytest -v
```

## Disclaimer

**Not financial advice. Use entirely at your own risk.**

`naughty` is provided strictly for educational, research, and software development purposes. Nothing in this repository constitutes financial, investment, trading, legal, or tax advice. Algorithmic trading—especially in cryptocurrency, perpetual futures, and leveraged derivatives—carries a substantial risk of financial loss, including the complete loss of deployed capital, due to market volatility, slippage, liquidation, strategy or software defects, data feed issues, network interruptions, and exchange outages.

The authors, maintainers, and contributors (`voladelta`) make no warranties of any kind and **accept zero responsibility or liability for any financial loss, trading loss, lost profits, or other damages** resulting from the use or misuse of this software, whether in historical backtesting, paper trading, signal feeds, or live order execution. You are solely responsible for validating your strategies, configuring risk limits, safeguarding private keys, and all orders submitted from your accounts.

## License

Licensed under the [MIT License](./LICENSE).
