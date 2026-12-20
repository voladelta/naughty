# Live, Paper, Signal Feed, Parity & CLI Gotchas

Read canonical docs and CLI help for full flags, ledger schema, systemd units, and ops endpoints:
- CLI flags: `naughty <cmd> --help` and `docs/1.1-getting-started-and-cli.md`
- Live/paper/ops architecture: `docs/8-live-and-paper-trading.md` (`8.1` LiveNode, `8.2` aux bridge, `8.3` state/locks, `8.4` WAL ledger/watchdog, `8.5` systemd/ops, `8.6` signal feed & parity)
- Risk guards: `docs/4.4-risk-guards-and-oms-invariants.md`

## Live & Paper Contracts

- **3-way parity before deployment:** run `parity = nt.verify_parity(strat, data=..., timeframe=..., warmup_bars=..., restart_bar=...)` and require `parity.passed and parity.trade_parity_checked` whenever using custom UDFs, stateful ops, or multi-sleeve models (check `parity.warmup_trades_skipped` when trade parity is skipped).
- **Venue credentials & auth:** keep keys in the environment (`HL_PRIVATE_KEY` / `HYPERLIQUID_PRIVATE_KEY`, `BINANCE_API_KEY` / `BINANCE_API_SECRET`) and pass `--env-file` with `--service` so secrets never enter unit files. Without `--venue`, the live CLI can reuse the strategy’s attached adapter. Hyperliquid checks an explicit Python `private_key=` first, then the adapter key, process environment and finally the adapter’s `env_file` or, by default, `~/.env`. Verify the effective signer, account and vault against the authorized target without printing secrets.
- **Service authentication.** For bearer auth, CLI `naughty run signal-feed` reads `NAUGHTY_SIGNAL_AUTH_TOKEN`, while Python `nt.signal_feed(...)` does not read that env var and defaults to `auth_token=None` (disabling bearer auth; pass `auth_token=...` explicitly); `NAUGHTY_OPS_TOKEN` and `NAUGHTY_OPS_CONTROL_TOKEN` belong to `naughty ops serve`. Custom live venues implementing `discover_live_universe` must accept `exclude`, `account_address`, and `vault_address` kwargs.
- **Risk circuit breakers:** `nt.RiskLimits(...)` never blocks reduce-only exits or emergency flattens. Use `allocated_capital` + `isolate_positions=True` when sharing an account across strategies.
- **State, locking & control protocol:** Linux-only locking uses `fcntl.flock` directly (no Windows fallback). Formats have no in-place migration: `ledger.db` strictly requires schema v4 (`RuntimeError` otherwise), and `strategy_state.json` strictly requires envelope/inner v2 under `"naughty_state"` (use a fresh `state_dir` for legacy runs; `read_strategy_halt_status()` / `naughty ps` silently returns `(False, False, None)` on pre-v2 checkpoints). Control files `.halt_request`/`.resume_request` coordinate via `.control.lock`: halt wins unless resume has a strictly newer timezone-aware timestamp (ties/missing/invalid/naive favor halt), failed checkpoints leave requests pending for retry, and malformed `.resume_request` files are logged and ignored until replaced. Read `events.jsonl` with `naughty logs <target> --source events`. Inspect the SQLite ledger with `naughty ops schema` and `naughty ops sql`. Keep the directory unique per strategy instance.
- **Live paper & `trade-gw` signal feed:** `nt.paper` streams live exchange feeds into Nautilus Rust Sandbox (supports `universe_refresh_secs` hot-adds—defaults to `300.0`s when dynamic discovery is used, pass `0` to disable—`< 1m` HL trade-bar synthesis, systemd `sd_notify`, and `StaleFeedError` stall detection). `nt.signal_feed` broadcasts paper `desired_position` over WebSocket and prints a `naughty-import:v1:...` token.
- **Binance live defaults:** `nt.Binance(market="usdm" | "coinm")` defaults to Isolated Margin per tradable symbol in live execution (`margin_type="isolated"`; pass `margin_type="cross"` or `futures_margin_types=...` to override). Mode A enforces directional instrument `PERCENT_PRICE` bounds on limit orders (`multiplierUp` for BUY, `multiplierDown` for SELL), and `nt.Binance(market=...).fetch_percent_price_bounds(...)` (instance method) queries live per-symbol filter bounds.
- **Generic live venues:** `from naughty.adapters import NautilusVenue, list_supported_nautilus_venues` (not top-level `nt.`) supports installed Nautilus venues (`"okx"`, `"bybit"`, `"kraken"`, etc.) alongside `nt.Hyperliquid` and `nt.Binance`.

## CLI Entrypoints (`naughty <cmd> --help`, all leaf subcommands support `--json` & `-q`)

- **Scaffold & refresh:** `naughty init [folder]` (`--skill-only` refreshes `.agents/skills/naughty/` in place).
- **Research:** `naughty backtest`, `naughty sweep`, `naughty validate`.
- **Dry runs.** `naughty run dry` imports and inspects the strategy, then compiles when bound. The dry-run engine sends no live orders. Module code and data loaders can have side effects.
- **Execution:** `naughty run paper`, `naughty run signal-feed`, `naughty run live --confirm-live`.
- **Supervision:** `naughty ps`/`list`, `naughty logs`, `naughty report`, `naughty halt`/`resume`, `naughty flatten`, `naughty stop`.
- **Fleet ops:** `naughty ops serve`, `naughty ops sql <target> <sql>`, `naughty ops schema`.

## Readiness and recovery

1. Verify the intended account, venue, symbol bindings, resolution, timeframe, strategy revision, startup history, risk limits, signer identity and state path. Compare with the tested configuration. Keep tokens and import strings out of reports.
2. For required parity, use representative data and exercise restart. In `run dry --verify-parity --json`, check both `parity.passed` and `parity.trade_parity_checked`. A skipped trade comparison is inconclusive even on exit code 0. Check `parity.warmup_trades_skipped`. Investigate positions opened during hydration, choose a defensible pre-roll with sufficient history and rerun. Never discard trades merely to obtain a pass.
3. Before live use, review an authorized paper or signal-feed run with matching settings. Confirm feed freshness, expected decisions, ledger writes and halt procedures. Require explicit live authorization and `confirm_live=True` for Python or `--confirm-live` for CLI.
4. On a stale feed, restart or checkpoint mismatch, inspect status, logs, lock owner, fingerprint and broker orders/positions against the ledger. Preserve state. Resolve mismatches before resuming. Before stopping or restarting, check `flatten_on_stop` and any pending `.flatten_request`. Either can trigger emergency cancellation and position closes during shutdown even without `stop --flatten`. Confirm authorization for those effects before proceeding. Verify the resulting state after any authorized intervention.
