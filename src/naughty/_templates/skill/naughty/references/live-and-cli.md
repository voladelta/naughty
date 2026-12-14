# Live, Paper, Signal Feed, Parity & CLI Reference

Read canonical docs for full flags, state/ledger schemas, systemd units, and ops endpoints:
- CLI reference: `docs/1.1-getting-started-and-cli.md` (or run `naughty <cmd> --help`)
- Live & paper architecture: `docs/8-live-and-paper-trading.md`
  - `8.1` LiveNode orchestration, `8.2` aux feed bridge, `8.3` state dir/locking/control,
    `8.4` SQLite WAL ledger/funding/watchdog, `8.5` systemd/reporting/ops, `8.6` signal feed & parity
- Risk guards & OMS invariants: `docs/4.4-risk-guards-and-oms-invariants.md`

## Python Runtime Surface (`nt.*` / `naughty.live`)

- **`nt.paper(strat, *, timeframe="1m", symbol=None, symbols=None, venue=None, universe_refresh_secs=None, capital=100_000.0, fees=None, fee_model=None, risk_limits=None, state_dir=None, hydrate_warmup=False, warmup_bars=None, stop_event=None, on_bar_step=None, stale_feed_timeout="auto", log_level=None, ...)`:** streams live venue data into Nautilus Rust `SandboxExecutionClient` (defaults to Hyperliquid; accepts `"binance"`, `"okx"`, `nt.Binance(...)`, `NautilusVenue(...)`). Hot-adds new listings via `universe_refresh_secs`, emits systemd `sd_notify` heartbeats, and raises `nt.StaleFeedError` on silent WS stalls.
- **`nt.signal_feed(strat, *, host="127.0.0.1", port=8765, account=None, auth_token=None, symbol_map=None, max_notional_usd=None, exec_style="market", disconnect_flatten_after_ms=30_000, **paper_kwargs)`:** broadcasts paper `desired_position` over WebSocket to `trade-gw` (`TradeGwSignalFeed` / `SignalFeedProtocol`), printing a `naughty-import:v1:...` token.
- **`nt.live(strat, *, confirm_live=True, venue=None, account_address=None, vault_address=None, risk_limits=None, flatten_on_stop=False, allocated_capital=None, isolate_positions=False, ...)`:** real execution; requires `confirm_live=True` and reads venue secrets from env (`HL_PRIVATE_KEY` / `HYPERLIQUID_PRIVATE_KEY`, `BINANCE_API_KEY` / `BINANCE_API_SECRET`, etc.).
- **Risk circuit breakers:** `nt.RiskLimits(max_drawdown_pct=..., max_daily_loss_pct=..., max_daily_loss_usd=..., max_order_notional_usd=..., max_gross_leverage=..., max_consecutive_rejections=..., on_trip="flatten_and_halt"|"halt", stop_on_trip=False)`. Reduce-only exits/flattens are never blocked. Use `allocated_capital` + `isolate_positions=True` for shared-account isolation.
- **Persistence & WAL ledger:** Setting `state_dir` enables exclusive `StateDirLock`, plan-fingerprint-checked atomic checkpoints (`CheckpointCompatibilityError` on incompatible strategy/plan changes), rotating `events.jsonl`, and concurrent WAL `<state_dir>/ledger.db` (schema v3: fills, trades, hourly funding attribution, equity snapshots, `v_execution_tca`, `v_daily_pnl`, `v_symbol_pnl`). Inspect via `nt.load_live_state(state_dir)` or `naughty report` / `naughty ops sql`.
- **3-way parity check:** `parity = nt.verify_parity(strat, data=..., timeframe=..., warmup_bars=..., restart_bar=...)` verifies cold backtest vs warm hydration vs checkpoint restart (`assert parity.passed, parity.mismatches`).

## CLI Command Router (`naughty`)

Every command supports `-q`/`--quiet` and `--json`. Run `naughty <cmd> --help` or see `docs/1.1-getting-started-and-cli.md` for all flags.

| Command | Purpose |
| :--- | :--- |
| `naughty init [folder]` | Scaffold a `uv` project with `AGENTS.md`, `.agents/skills/naughty/`, and starter strategy. Use `--skill-only` (defaults to `.`) to refresh the skill after upgrades. |
| `naughty backtest <target>` | Run `nt.run(...)` on `path.py[:attr]` or `pkg.mod[:attr]` (auto-discovers `FEE_MODEL` / `build_fee_model`). Supports `-t`, `-s`/`--symbols`, `-d`, `--start`/`--end`/`--duration`, `--param K=V`, `--tearsheet`, `--diagnose`, `--validate`. |
| `naughty sweep <target>` | Expand `@nt.strategy` grid via `nt.sweep(...)`. Supports `--where EXPR`, `--export`, `--export-returns`, `--include-ledger`, `--validate`, `--tearsheet`. |
| `naughty validate <target>` | Layer-1 `--report` (default) and Layer-2 `--mcpt`, `--walk-forward`, `--stress`, or `--all`. |
| `naughty run dry <target>` | Static `inspect()` + `compile()` check with zero network calls and zero orders (optional `--verify-parity`). |
| `naughty run paper <target>` | Live feed + Nautilus Sandbox (`--venue`, `--service`, `--env-file`, `--state-dir`, `--hydrate-warmup`, risk/isolation/watchdog/retention flags). |
| `naughty run signal-feed <target>` | Paper WebSocket `desired_position` broadcast to `trade-gw` (reads `NAUGHTY_SIGNAL_AUTH_TOKEN` from env). |
| `naughty run live <target>` | Real execution; requires `--confirm-live` and env-only credentials (with `--service`, always pass `--env-file`, never inline secrets). |
| `naughty ps` / `list` / `logs` / `report` | Inspect runs (`RUNNING`/`STALE`/`halted`), tail `events.jsonl` or `journalctl`, or query WAL `ledger.db` PnL/positions/trades/fills. |
| `naughty halt` / `resume` / `flatten` / `stop` | Durable reduce-only halt/resume, emergency flatten (`.flatten_request` + zero-open-position confirmation), and graceful stop (`--flatten`, `--clean`). |
| `naughty ops serve` / `sql` / `schema` | Fleet HTTP/Prometheus daemon + alert relayer (`NAUGHTY_OPS_TOKEN` / `NAUGHTY_OPS_CONTROL_TOKEN`), sandboxed read-only SQL against `ledger.db`, and schema v3 DDL prompt. |
