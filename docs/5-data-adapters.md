# Data Adapters

Attach adapters to a strategy with `.use(...)`. Choose a source of historical bars for backtests and an execution venue for paper or live trading. One adapter can fill both roles.

| Adapter | Backtest contribution | Paper and live use |
| --- | --- | --- |
| [`nt.Binance`](./5.3-binance-vision-adapter.md) | Binance Vision bars, quote volume, optional futures funding and open interest, venue and fees | Nautilus data and execution clients |
| [`nt.Hyperliquid`](./5.2-hyperliquid-adapter.md) | Instrument IDs, venue and fees only | Perpetuals and HIP-3 execution, market data and sub-minute bars |
| [`nt.OxArchive`](./5.4-oxarchive-microstructure-adapter.md) | Hyperliquid bars, microstructure data and synthetic ticks | Warmup, liquidation feed and auxiliary polling |
| [`nt.ParquetTradFi` and `nt.YahooTradFi`](./5.5-tradfi-reference-adapters.md) | Read-only reference bars | Yahoo exposes `fetch_latest()` |

For example, pair the Hyperliquid venue with historical data for the same coin. This snippet configures the data sources. It makes no network requests.

```python
import naughty as nt

venue = nt.Hyperliquid(hip3=False, symbols=["BTC"])
history = nt.OxArchive(cache_dir="./hl_cache", symbols=["BTC"])
strategy = nt.Strategy("btc_perp").use(venue, history)
assert venue.capabilities().supports_execution
assert history.capabilities().provides_ohlcv
```

After adding signals and orders, call [`strategy.inspect()`](./3.3-strategy-plan-and-static-inspection.md) to check stream and resolution requirements. Omit `data=` when calling `nt.run` or `nt.sweep` to use adapter loading. Verify the actual symbol set, date coverage and missing values before interpreting results. Static capabilities cannot guarantee a particular archive contains usable observations.

## How the runner uses adapters

[AdapterProtocol](../src/naughty/streams.py) defines four members. The runner uses `name` for identification, `capabilities()` for advertised features and `can_provide_symbol(symbol)` for routing. It calls `load_backtest(plan, timeframe=..., symbols=..., start=..., end=...)` for historical inputs.

- A loader can return `None` when it has nothing to contribute. A venue can return a bundle with empty `bars` and useful metadata.
- `AdapterDataBundle.bars[symbol][timeframe]` holds a Polars frame with UTC nanosecond close timestamps. Other fields include `instruments`, `instrument_specs`, `ticks`, `venue_spec` and `fees`.
- `tradeable_symbols` and `reference_symbols` distinguish execution targets from inputs to signals. For example, an OxArchive symbol can be tradeable even though OxArchive cannot submit orders. A TradFi reference stays read-only.
- `WarmupAdapterProtocol` adds `hydrate_warmup_bulk()`. `LiveAuxPollerProtocol` advertises REST streams, polling intervals and `poll_live_aux()`. Live auxiliary values can travel as `AuxStreamUpdate` events.

For a custom source, start with [Adapter Base Infrastructure](./5.1-adapter-base-infrastructure.md). For execution, [LiveVenueAdapter](../src/naughty/adapters/live_venue.py) requires symbol mapping and client factories/configuration in addition to live and execution capabilities. Use `naughty.adapters.list_supported_nautilus_venues()` to check the installed integrations. See [Live and Paper Trading](./8-live-and-paper-trading.md) for node setup.
