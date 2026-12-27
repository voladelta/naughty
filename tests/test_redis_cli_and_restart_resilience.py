"""Tests for CLI Redis execution cache flags and systemd/warmup restart resilience."""

from __future__ import annotations

import gc
import shutil
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
from nautilus_trader.common import CacheConfig, Environment
from nautilus_trader.infrastructure import RedisCacheConfig
from nautilus_trader.live import LiveNode
from nautilus_trader.model import TraderId
lazy import polars as pl

import naughty as nt
from naughty.cli import main as cli_main
from naughty.live.ledger import LiveLedger
from naughty.live.node import LiveResult, _build_live_instrument_map, _read_pinned_ledger_positions
from naughty.live.service import (
    CommandResult,
    RunStatus,
    ServiceError,
    build_service_exec_start,
    inspect_run_status,
    install_and_start_service,
    load_run_manifest,
    mark_manifest_started,
    render_systemd_unit,
    stop_run,
)

if TYPE_CHECKING:
    from collections.abc import Collection, Sequence

_CLOSE = nt.close


def _write_cli_strategy(path: Path, name: str = "redis_cli_strat") -> Path:
    path.write_text(
        "import naughty as nt\n"
        f"strategy = (\n"
        f"    nt.Strategy({name!r})\n"
        f"    .use(nt.Hyperliquid(hip3=False))\n"
        f"    .weights(nt.close * 0.0)\n"
        f")\n",
        encoding="utf-8",
    )
    return path


def _dummy_live_result(trader_id: str = "NAUGHTY-PAPER") -> LiveResult:
    return LiveResult(
        mode="paper",
        strategy_name="redis_cli_strat",
        trader_id=trader_id,
        timeframe="1m",
        environment="mainnet",
        traded_symbols=("BTC",),
        reference_symbols=(),
        elapsed_seconds=0.1,
        quotes_received=0,
        trades_received=0,
        bars_received=0,
        mark_updates=0,
        index_updates=0,
        funding_updates=0,
        aux_updates=0,
        warmup_bars_loaded=0,
    )


def test_cli_redis_cache_defaults_and_env_resolution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    strat_file = _write_cli_strategy(tmp_path / "strat.py")
    captured: dict[str, Any] = {}

    def _fake_paper(strategy: Any, **kwargs: Any) -> LiveResult:
        captured.clear()
        captured.update(kwargs)
        return _dummy_live_result(trader_id=kwargs["trader_id"])

    monkeypatch.setattr(nt, "paper", _fake_paper)
    for var in ("REDIS_HOST", "REDIS_PORT", "REDIS_USERNAME", "REDIS_PASSWORD"):
        monkeypatch.delenv(var, raising=False)

    # Default local no-auth Redis (127.0.0.1:6379, no username/password, auto unique trader_id)
    rc = cli_main(
        [
            "run",
            "paper",
            str(strat_file),
            "--symbol",
            "BTC",
            "--name",
            "alpha-bn",
            "--state-dir",
            str(tmp_path / "state1"),
            "--redis-cache",
            "--quiet",
        ]
    )
    assert rc == 0
    assert captured["trader_id"] == "NAUGHTY-ALPHA-BN"
    cfg = captured["cache_database_config"]
    assert cfg.host == "127.0.0.1"
    assert cfg.port == 6379
    assert cfg.username is None
    assert cfg.password is None
    assert cfg.ssl is False

    # Env overrides + explicit CLI overrides + explicit trader_id
    monkeypatch.setenv("REDIS_HOST", "10.0.0.5")
    monkeypatch.setenv("REDIS_PORT", "6387")
    monkeypatch.setenv("REDIS_USERNAME", "alice")
    monkeypatch.setenv("REDIS_PASSWORD", "s3cr3t")
    rc = cli_main(
        [
            "run",
            "paper",
            str(strat_file),
            "--symbol",
            "BTC",
            "--trader-id",
            "AP-MASTER-BN",
            "--redis-host",
            "127.0.0.2",
            "--redis-ssl",
            "--quiet",
        ]
    )
    assert rc == 0
    assert captured["trader_id"] == "AP-MASTER-BN"
    cfg2 = captured["cache_database_config"]
    assert cfg2.host == "127.0.0.2"
    assert cfg2.port == 6387
    assert cfg2.username == "alice"
    assert cfg2.password == "s3cr3t"
    assert cfg2.ssl is True


def test_cli_redis_and_trader_id_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    strat_file = _write_cli_strategy(tmp_path / "strat.py")
    monkeypatch.setattr(nt, "paper", lambda *_a, **_kw: _dummy_live_result())

    # TraderId without hyphen is rejected eagerly before launching or installing a service.
    assert (
        cli_main(
            [
                "run",
                "paper",
                str(strat_file),
                "--symbol",
                "BTC",
                "--trader-id",
                "NOHYPHEN",
                "--quiet",
            ]
        )
        == 2
    )
    # Redis port 0 is rejected.
    assert (
        cli_main(
            [
                "run",
                "paper",
                str(strat_file),
                "--symbol",
                "BTC",
                "--redis-port",
                "0",
                "--quiet",
            ]
        )
        == 2
    )
    # Invalid REDIS_PORT env is rejected.
    monkeypatch.setenv("REDIS_PORT", "not-a-port")
    assert (
        cli_main(
            [
                "run",
                "paper",
                str(strat_file),
                "--symbol",
                "BTC",
                "--redis-cache",
                "--quiet",
            ]
        )
        == 2
    )


def test_service_exec_start_redis_flags_and_secret_guard(tmp_path: Path) -> None:
    exec_start = build_service_exec_start(
        mode="paper",
        target=str(tmp_path / "strat.py"),
        state_dir=tmp_path / "state",
        name="bn-v2",
        timeframe="15m",
        trader_id="AP-MASTER-BN-V2",
        redis_cache=True,
        redis_host="127.0.0.1",
        redis_port=6387,
        redis_ssl=True,
    )
    assert "--redis-cache" in exec_start
    assert "--redis-host 127.0.0.1" in exec_start
    assert "--redis-port 6387" in exec_start
    assert "--redis-ssl" in exec_start
    assert "--trader-id AP-MASTER-BN-V2" in exec_start

    unit = render_systemd_unit(
        name="bn-v2",
        mode="paper",
        strategy_name="bn-v2-strat",
        exec_start=exec_start,
        working_dir=tmp_path,
    )
    assert "NotifyAccess=all" in unit
    assert "TimeoutStartSec=600" in unit
    assert "WatchdogSec=180s" in unit

    with pytest.raises(ServiceError, match="REDIS_PASSWORD"):
        render_systemd_unit(
            name="bad",
            mode="paper",
            strategy_name="bad-strat",
            exec_start="REDIS_PASSWORD=secret naughty run paper strat.py",
            working_dir=tmp_path,
        )


def test_cli_service_install_auto_pins_unique_trader_id_for_redis(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    strat_file = _write_cli_strategy(tmp_path / "strat.py")
    captured: dict[str, Any] = {}

    def _fake_install(**kwargs: Any) -> Any:
        captured.update(kwargs)
        return type(
            "_Inst",
            (),
            {
                "unit_name": "naughty-my-paper.service",
                "unit_path": tmp_path / "naughty-my-paper.service",
                "state_dir": kwargs["state_dir"],
            },
        )()

    monkeypatch.setattr("naughty.cli._live_cmd.install_and_start_service", _fake_install)
    rc = cli_main(
        [
            "run",
            "paper",
            str(strat_file),
            "--name",
            "my-paper",
            "--state-dir",
            str(tmp_path / "state"),
            "--redis-cache",
            "--service",
            "--quiet",
        ]
    )
    assert rc == 0
    assert "--redis-cache" in captured["exec_start"]
    assert "--trader-id NAUGHTY-MY-PAPER" in captured["exec_start"]


def test_systemd_activating_exit_code_3_is_running_stoppable_and_blocks_reinstall(
    tmp_path: Path,
) -> None:
    state_dir = tmp_path / "run_activating"
    unit_name = "naughty-activating.service"
    mark_manifest_started(
        state_dir=state_dir,
        name="activating",
        mode="paper",
        strategy_name="strat",
        timeframe="15m",
        target="strat.py",
        symbols=("BTC",),
        unit_name=unit_name,
        pid=999_999_999,  # dead PID simulating RestartSec backoff / Type=notify warmup
    )

    commands_run: list[tuple[str, ...]] = []

    def _runner(argv: Sequence[str]) -> CommandResult:
        commands_run.append(tuple(argv))
        if argv[:3] == ["systemctl", "--user", "is-active"]:
            # systemd returns rc=3 when unit state is `activating`.
            return CommandResult(returncode=3, stdout="activating\n", stderr="")
        return CommandResult(returncode=0, stdout="", stderr="")

    snap = inspect_run_status(state_dir, command_runner=_runner)
    assert snap.status is RunStatus.RUNNING
    assert snap.unit_active is True

    # stop_run must invoke `systemctl --user stop` even when is-active exited with code 3.
    stop_run(state_dir, command_runner=_runner)
    assert ("systemctl", "--user", "stop", unit_name) in commands_run

    # install_and_start_service must refuse to overwrite an activating service.
    unit_dir = tmp_path / "systemd"
    unit_dir.mkdir()
    existing_unit = unit_dir / unit_name
    existing_unit.write_text(f"ExecStart=naughty --state-dir {state_dir}\n", encoding="utf-8")
    with pytest.raises(ServiceError, match="Refusing to reinstall a running service"):
        install_and_start_service(
            name="activating",
            mode="paper",
            strategy_name="strat",
            target="strat.py",
            timeframe="15m",
            symbols=("BTC",),
            exec_start=f"naughty run paper strat.py --state-dir {state_dir}",
            working_dir=tmp_path,
            state_dir=state_dir,
            systemd_dir=unit_dir,
            command_runner=_runner,
        )


def test_dynamic_universe_pins_open_ledger_positions_on_restart(tmp_path: Path) -> None:
    state_dir = tmp_path / "dyn_pin"
    state_dir.mkdir()
    with LiveLedger.for_state_dir(state_dir) as ledger:
        ledger.record_session_start(
            run_name="dyn_pin",
            mode="paper",
            strategy_name="dyn_strat",
            trader_id="AP-DYN-1",
            timeframe="1h",
            environment="mainnet",
            symbols=("BTC", "SOL"),
            reference_symbols=(),
            initial_capital=10_000.0,
            quote_currency="USDC",
        )
        ledger.upsert_position(
            position_id="POS-SOL-1",
            instrument_id="SOL-USD-PERP.HYPERLIQUID",
            symbol="SOL",
            side="LONG",
            qty=5.0,
            signed_qty=5.0,
            multiplier=1.0,
            avg_px_open=150.0,
            mark_px=155.0,
            realized_pnl=0.0,
            ts_opened=1_700_000_000_000_000_000,
            ts_updated=1_700_000_000_000_000_000,
        )

    pinned = _read_pinned_ledger_positions(state_dir, ".HYPERLIQUID")
    assert pinned == {"SOL": "SOL-USD-PERP.HYPERLIQUID"}

    class _DynamicHL(nt.Hyperliquid):
        def fetch_perp_universe(
            self,
            *,
            exclude: Collection[str] = (),
            timeout: float = 6.0,
            transport: Any = None,
            client: Any = None,
        ) -> list[str]:
            del exclude, timeout, transport, client
            # SOL dropped out of top-N volume discovery on restart!
            return ["BTC", "ETH"]

    strat = (
        nt.Strategy("dyn_strat")
        .use(_DynamicHL(hip3=False))
        .universe(top=2, by=_CLOSE)
        .weights(_CLOSE * 0.0)
    )
    inst_map, traded_syms, ref_syms = _build_live_instrument_map(
        strat,
        _DynamicHL(hip3=False),
        None,
        None,
        timeframe="1h",
        pinned_instruments=pinned,
    )
    assert "SOL" in traded_syms
    assert inst_map["SOL"] == "SOL-USD-PERP.HYPERLIQUID"
    assert set(traded_syms) == {"BTC", "ETH", "SOL"}
    assert ref_syms == ()


def test_early_stop_event_aborts_warmup_and_marks_manifest_stopped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stop_event = threading.Event()
    warmup_calls = 0
    run_called = False

    class _AbortingWarmupHL(nt.Hyperliquid):
        def hydrate_warmup_bulk(
            self,
            symbols: Sequence[str],
            *,
            timeframe: str,
            lookback_bars: int,
            required_streams: frozenset[str] = frozenset(),
        ) -> dict[str, pl.DataFrame]:
            nonlocal warmup_calls
            del symbols, timeframe, lookback_bars, required_streams
            warmup_calls += 1
            stop_event.set()
            return {}

    class _FakeHandle:
        def stop(self) -> None:
            pass

    class _FakeNode:
        def add_actor(self, actor: Any) -> None:
            pass

        def add_strategy(self, strategy: Any) -> None:
            pass

        def handle(self) -> _FakeHandle:
            return _FakeHandle()

        def run(self) -> None:
            nonlocal run_called
            run_called = True

        def dispose(self) -> None:
            pass

    class _FakeBuilder:
        def __getattr__(self, _name: str) -> Any:
            return lambda *_a, **_kw: self

        def build(self) -> _FakeNode:
            return _FakeNode()

    class _FakeLiveNode:
        @staticmethod
        def builder(*_a: Any, **_kw: Any) -> _FakeBuilder:
            return _FakeBuilder()

    monkeypatch.setattr(sys.modules["naughty.live.node"], "LiveNode", _FakeLiveNode)
    if "naughty.live" in sys.modules:
        monkeypatch.setattr(sys.modules["naughty.live"], "LiveNode", _FakeLiveNode, raising=False)

    strat = (
        nt.Strategy("early_stop_strat")
        .use(_AbortingWarmupHL(hip3=False))
        .long(enter=_CLOSE.tf("1h") < _CLOSE)
        .size(qty=1.0)
    )

    state_dir = tmp_path / "early_stop"
    nt.paper(
        strat,
        timeframe="15m",
        symbol="BTC",
        state_dir=state_dir,
        run_name="early-stop",
        hydrate_warmup=True,
        warmup_bars=5,
        stop_event=stop_event,
    )
    # Aborted after first warmup step (1h), never fetched 15m, never ran LiveNode.
    assert warmup_calls == 1
    assert run_called is False
    manifest = load_run_manifest(state_dir)
    assert manifest is not None
    assert manifest.stopped_at_utc is not None
    assert inspect_run_status(state_dir).status is RunStatus.STOPPED


def _find_redis_server() -> str | None:
    found = shutil.which("redis-server")
    if found:
        return found
    local_bin = Path.home() / ".local" / "bin" / "redis-server"
    return str(local_bin) if local_bin.is_file() else None


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def test_real_default_no_auth_redis_livenode_build_and_restart(tmp_path: Path) -> None:
    redis_bin = _find_redis_server()
    if redis_bin is None:
        pytest.skip("redis-server binary not installed")

    port = _free_port()
    data_dir = tmp_path / "redis_data"
    data_dir.mkdir()
    proc = subprocess.Popen(
        [
            redis_bin,
            "--bind",
            "127.0.0.1",
            "--port",
            str(port),
            "--dir",
            str(data_dir),
            "--appendonly",
            "yes",
            "--save",
            "",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        # Wait for Redis TCP port to accept connections.
        deadline = time.monotonic() + 5.0
        ready = False
        while time.monotonic() < deadline:
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                    ready = True
                    break
            except OSError:
                time.sleep(0.05)
        assert ready, f"ephemeral redis-server failed to listen on 127.0.0.1:{port}"

        # Build and dispose twice against the same no-auth Redis instance (simulating restart).
        for _ in range(2):
            builder = LiveNode.builder(
                "NAUGHTY-NOAUTH-TEST",
                TraderId("NAUGHTY-NOAUTH-TEST"),
                Environment.SANDBOX,
            )
            builder.with_cache_database_factory(RedisCacheConfig(host="127.0.0.1", port=port))
            builder.with_reconciliation(False)
            builder.with_cache_config(
                CacheConfig(
                    use_trader_prefix=True,
                    use_instance_id=False,
                    flush_on_start=False,
                    save_market_data=False,
                    persist_account_events=True,
                )
            )
            node = builder.build()
            node.dispose()
            del node, builder
            gc.collect()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
