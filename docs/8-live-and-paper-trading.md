# Live and Paper Trading

All three runners accept a strategy and use live venue data. Choose the runner by who should execute the orders.

| Python | CLI | Execution |
| --- | --- | --- |
| `nt.paper()` | `naughty run paper` | The Nautilus sandbox simulates fills. |
| `nt.signal_feed()` | `naughty run signal-feed` | The sandbox simulates fills and publishes target quantities. A connected trade-gw account can place real orders. |
| `nt.live()` | `naughty run live` | The venue client submits orders directly. Python requires `confirm_live=True` and the CLI requires `--confirm-live`. |

## Start with a bounded paper run

For a single-symbol BTC strategy on Hyperliquid, pass the strategy object as `strategy`. Use a fresh directory for a new account. This example needs a network connection.

```python
import naughty as nt

result = nt.paper(
    strategy,
    venue="hyperliquid",
    symbol="BTC",
    timeframe="1m",
    capital=100_000,
    state_dir="./btc-paper",
    max_seconds=180,
)
print(result.summary())
print(result.bars_received, result.risk_tripped, result.ledger_path)
```

A short session can finish before indicators warm up. Check the bar and stream counters before interpreting a lack of trades. Stopping leaves positions open by default. A sandbox restart with open positions requires a matching persistent execution cache.

## Where to go next

- [Configure the node](./8.1-live-node-orchestration.md) to resolve symbols, load warmup data and interpret `LiveResult`.
- [Check subscriptions](./8.2-auxiliary-feed-bridge-and-subscription-planning.md) when an input such as open interest is missing.
- [Recover a session](./8.3-state-directory-locking-and-control-requests.md) or request a halt, resume or flatten.
- [Inspect the ledger](./8.4-ledger-funding-attribution-and-watchdog.md) for funding, equity and stale-feed behavior.
- [Manage a service](./8.5-service-supervision-reporting-and-ops.md) with systemd, reports, logs and the ops API.
- [Publish targets or verify parity](./8.6-signal-feed-and-backtest-live-parity.md) to test an external router or compare replay paths offline.
