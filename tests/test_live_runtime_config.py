"""Validation table for the assembled live runtime and bridge configuration."""

from types import SimpleNamespace
from typing import Any

import pytest

import naughty as nt
from naughty.live.bridge import (
    BridgeRuntimeConfig,
    BridgeSessionConfig,
    LiveBridgeConfig,
)
from naughty.live.runtime_config import LiveRuntimeConfig


def _config(**kwargs: Any) -> LiveRuntimeConfig:
    mode = kwargs.pop("mode", "paper")
    return LiveRuntimeConfig.from_kwargs(nt.Strategy("cfg"), mode=mode, **kwargs)


def test_runtime_config_maps_public_kwargs_into_groups() -> None:
    cfg = _config(
        state_dir="/tmp/run",
        symbol="BTC",
        capital=1_000.0,
        warmup_bars=5,
        _manifest_target="target",
    )
    assert cfg.strategy.symbol == "BTC"
    assert cfg.execution.capital == 1_000.0
    assert cfg.warmup.warmup_bars == 5
    assert cfg.state.state_dir == "/tmp/run"
    assert cfg.state.manifest_target == "target"


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"max_seconds": 0}, "max_seconds"),
        ({"max_seconds": float("inf")}, "max_seconds"),
        ({"max_seconds": True}, "max_seconds"),
        ({"warmup_bars": 0}, "warmup_bars"),
        ({"reconciliation_lookback_mins": -1}, "reconciliation_lookback_mins"),
        ({"timeout_connection_secs": 0}, "timeout_connection_secs"),
        ({"events_max_bytes": -1}, "events_max_bytes"),
        ({"events_backup_count": -1}, "events_backup_count"),
        ({"universe_refresh_secs": -1.0}, "universe_refresh_secs"),
        ({"equity_downsample_bucket_secs": float("inf")}, "equity_downsample_bucket_secs"),
        ({"stale_feed_timeout": "not-a-duration"}, "stale_feed_timeout"),
        ({"on_disconnect": "bogus"}, "on_disconnect"),
        ({"on_disconnect": "flatten_and_halt"}, "state_dir"),
        ({"log_level": "BOGUS"}, "log_level"),
        (
            {"mode": "live", "signal_feed": SimpleNamespace(target_mode="qty")},
            "signal_feed",
        ),
        (
            {"signal_feed": SimpleNamespace(target_mode="notional")},
            "target_mode",
        ),
    ],
)
def test_runtime_config_validation_table(kwargs: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _config(**kwargs)


def test_bridge_config_defaults_and_nested_validation() -> None:
    def _cfg(**kwargs: Any) -> LiveBridgeConfig:
        return LiveBridgeConfig(compiled_strategy=None, event_logger=None, **kwargs)

    cfg = _cfg()
    assert cfg.market.live_venue is None
    assert cfg.session.on_disconnect == "restart"
    assert cfg.runtime.equity_snapshot_interval_secs is not None

    with pytest.raises(ValueError, match="on_disconnect"):
        _cfg(session=BridgeSessionConfig(on_disconnect="bogus"))
    with pytest.raises(ValueError, match="equity_downsample_bucket_secs"):
        _cfg(runtime=BridgeRuntimeConfig(equity_downsample_bucket_secs=float("inf")))
    with pytest.raises(ValueError, match="max_seconds"):
        _cfg(runtime=BridgeRuntimeConfig(max_seconds=float("nan")))
