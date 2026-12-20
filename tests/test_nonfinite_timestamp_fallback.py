import numpy as np
import pytest

from naughty.adapters.base import extract_ts_ms, parse_liquidation_row


@pytest.mark.parametrize("invalid", [np.float32("inf"), np.float32("-inf")])
def test_extract_skips_infinite_numpy_timestamp(invalid):
    row = {"primary": invalid, "backup": 1700000000123}
    assert extract_ts_ms(row, ("primary", "backup")) == row["backup"]


def test_liquidation_drops_infinite_timestamp():
    row = {"symbol": "BTC", "timestamp": float("inf"), "usd": 100, "side": "sell"}
    assert parse_liquidation_row(row) is None


def test_liquidation_drops_overflowing_notional() -> None:
    row = {"symbol": "BTC", "timestamp": 1700000000123, "usd": 10**400, "side": "sell"}
    assert parse_liquidation_row(row) is None
