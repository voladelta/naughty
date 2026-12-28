"""Regression tests for live/paper memory bounds, lazy Polars imports, and systemd env."""

from __future__ import annotations

import importlib
import subprocess
import sys
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import naughty as nt
from naughty.live.node import DEFAULT_LIVE_BAR_CAPACITY, DEFAULT_LIVE_DATA_CAPACITY
from naughty.live.service import DEFAULT_SERVICE_ENV, render_systemd_unit

if TYPE_CHECKING:
    from pathlib import Path

    import pytest


def test_streams_and_oxarchive_do_not_eagerly_import_polars() -> None:
    """Importing live/adapter modules must not eagerly load Polars on Python 3.15."""
    code = (
        "import sys\n"
        "import naughty\n"
        "import naughty.streams\n"
        "import naughty.live.node\n"
        "import naughty.live.service\n"
        "import naughty.adapters.hyperliquid\n"
        "import naughty.adapters.oxarchive\n"
        "import naughty.adapters.oxarchive.adapter\n"
        "import naughty.adapters.oxarchive.cache\n"
        "assert 'polars' not in sys.modules, 'polars was eagerly imported'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_render_systemd_unit_includes_memory_env_defaults(tmp_path: Path) -> None:
    """Rendered systemd units must include mimalloc and thread-pool memory bounds."""
    unit = render_systemd_unit(
        name="mem-check",
        mode="paper",
        strategy_name="demo",
        exec_start="/usr/bin/python -m naughty run paper demo.py",
        working_dir=tmp_path,
    )
    for entry in DEFAULT_SERVICE_ENV:
        assert f"Environment={entry}" in unit


class _RecordingHL(nt.Hyperliquid):
    def __init__(self, *, hip3: bool = False) -> None:
        super().__init__(hip3=hip3)
        self.data_cfg_kwargs: list[dict[str, Any]] = []

    def build_data_client_config(self, **kwargs: Any) -> Any:
        self.data_cfg_kwargs.append(dict(kwargs))
        return super().build_data_client_config(**kwargs)


def _patch_fake_live_node(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, tuple[Any, ...]]]:
    calls: list[tuple[str, tuple[Any, ...]]] = []

    class _FakeNode:
        def handle(self) -> Any:
            return SimpleNamespace(stop=lambda: None)

        def add_actor(self, _actor: Any) -> None:
            pass

        def add_strategy(self, _strat: Any) -> None:
            pass

        def run(self) -> None:
            pass

        def dispose(self) -> None:
            pass

    class _FakeBuilder:
        def __getattr__(self, name: str) -> Any:
            def _record(*args: Any, **_kwargs: Any) -> _FakeBuilder:
                calls.append((name, args))
                return self

            return _record

        def build(self) -> _FakeNode:
            return _FakeNode()

    monkeypatch.setattr(
        importlib.import_module("naughty.live"),
        "LiveNode",
        SimpleNamespace(builder=lambda *_a, **_kw: _FakeBuilder()),
    )
    return calls


def test_fixed_universe_hl_bounds_cache_and_disables_instrument_refresh(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Fixed-universe Hyperliquid runs bound CacheConfig and disable hourly HL refresh."""
    calls = _patch_fake_live_node(monkeypatch)
    hl = _RecordingHL(hip3=False)
    strat = nt.Strategy("fixed_hl_mem").use(hl).weights(nt.close * 0.0)

    nt.paper(
        strat,
        timeframe="15m",
        symbols=["BTC", "ETH"],
        state_dir=tmp_path / "fixed",
        max_seconds=0.05,
    )

    cache_calls = [args[0] for name, args in calls if name == "with_cache_config"]
    assert len(cache_calls) == 1
    assert cache_calls[0].data_capacity == DEFAULT_LIVE_DATA_CAPACITY
    assert cache_calls[0].bar_capacity == DEFAULT_LIVE_BAR_CAPACITY
    assert len(hl.data_cfg_kwargs) == 1
    assert hl.data_cfg_kwargs[0].get("update_instruments_interval_mins") == 0


def test_dynamic_refresh_hl_keeps_instrument_refresh_enabled(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """When universe refresh is enabled, Hyperliquid keeps periodic instrument refresh."""
    calls = _patch_fake_live_node(monkeypatch)
    hl = _RecordingHL(hip3=False)
    strat = nt.Strategy("dyn_hl_mem").use(hl).weights(nt.close * 0.0)

    nt.paper(
        strat,
        timeframe="15m",
        symbols=["BTC", "ETH"],
        universe_refresh_secs=3600.0,
        state_dir=tmp_path / "dyn",
        max_seconds=0.05,
    )

    cache_calls = [args[0] for name, args in calls if name == "with_cache_config"]
    assert len(cache_calls) == 1
    assert cache_calls[0].data_capacity == DEFAULT_LIVE_DATA_CAPACITY
    assert cache_calls[0].bar_capacity == DEFAULT_LIVE_BAR_CAPACITY
    assert len(hl.data_cfg_kwargs) == 1
    assert "update_instruments_interval_mins" not in hl.data_cfg_kwargs[0]
