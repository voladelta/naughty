# Live, Paper, Signal Feed, Parity & CLI Gotchas

Read canonical docs and CLI help for full flags, ledger schema, systemd units, and ops endpoints:
- CLI flags: `naughty <cmd> --help` and `docs/1.1-getting-started-and-cli.md`
- Live/paper/ops architecture: `docs/8-live-and-paper-trading.md` (`8.1` LiveNode, `8.2` aux bridge, `8.3` state/locks, `8.4` WAL ledger/watchdog, `8.5` systemd/ops, `8.6` signal feed & parity)
- Risk guards: `docs/4.4-risk-guards-and-oms-invariants.md`

## Live & Paper Contracts

- **3-way parity before deployment:** run `parity = nt.verify_parity(strat, data=..., timeframe=..., warmup_bars=..., restart_bar=...)` and require `parity.passed and parity.trade_parity_checked` whenever using custom UDFs, stateful ops, or multi-sleeve models (check `parity.warmup_trades_skipped` when trade parity is skipped).
- **Venue credentials & auth:** keep keys in the environment (`HL_PRIVATE_KEY` / `HYPERLIQUID_PRIVATE_KEY`, `BINANCE_API_KEY` / `BINANCE_API_SECRET`) and pass `--env-file` with `--service` so secrets never enter unit files. CLI `naughty run live --confirm-live` reads keys strictly from env (Python `nt.live(...)` also accepts explicit key kwargs, and `Hyperliquid`/`OxArchive` accept `env_file=`). For bearer auth, CLI `naughty run signal-feed` reads `NAUGHTY_SIGNAL_AUTH_TOKEN` while Python `nt.signal_feed(...)` requires explicit `auth_token=`; `NAUGHTY_OPS_TOKEN` and `NAUGHTY_OPS_CONTROL_TOKEN` belong to `naughty ops serve`.
- **Risk circuit breakers:** `nt.RiskLimits(...)` never blocks reduce-only exits or emergency flattens. Use `allocated_capital` + `isolate_positions=True` when sharing an account across strategies.
- **State dir & WAL ledger:** setting `state_dir` acquires an exclusive `StateDirLock`, validates checkpoints against strategy/plan fingerprints (`from naughty.compiler.persistence import CheckpointCompatibilityError` on incompatible edits), rotates `events.jsonl`, and writes concurrent WAL `<state_dir>/ledger.db` (schema v3 tables: `fills`, `trades`, `positions`, `events`, `funding_settlements`, `equity_snapshots`, `capital_flows`, `session_meta`; views: `v_execution_tca`, `v_daily_pnl`, `v_symbol_pnl`).
- **Live paper & `trade-gw` signal feed:** `nt.paper` streams live exchange feeds into Nautilus Rust Sandbox (supports `universe_refresh_secs` hot-adds, `< 1m` HL trade-bar synthesis, systemd `sd_notify`, and `StaleFeedError` stall detection). `nt.signal_feed` broadcasts paper `desired_position` over WebSocket and prints a `naughty-import:v1:...` token.

## CLI Entrypoints (`naughty <cmd> --help`, all support `--json` & `-q`)

- **Scaffold & refresh:** `naughty init [folder]` (`--skill-only` refreshes `.agents/skills/naughty/` in place).
- **Research:** `naughty backtest`, `naughty sweep`, `naughty validate`.
- **Execution:** `naughty run dry` (static `inspect()` + `compile()`, zero orders), `naughty run paper`, `naughty run signal-feed`, `naughty run live --confirm-live`.
- **Supervision:** `naughty ps`/`list`, `naughty logs`, `naughty report`, `naughty halt`/`resume`, `naughty flatten`, `naughty stop`.
- **Fleet ops:** `naughty ops serve`, `naughty ops sql <target> <sql>`, `naughty ops schema`.
