lazy from pathlib import Path

import numpy as np
import polars as pl
import pytest

from naughty.expr import InvalidExprError
from naughty.validation import ReturnLedger


def test_inputs_cannot_rewrite_recorded_results() -> None:
    timestamps = np.array([1, 2])
    returns = np.array([[0.1], [0.2]])
    ledger = ReturnLedger.from_matrix(returns, ts_event=timestamps)
    timestamps[1] = 3
    returns[0, 0] = -1.0
    assert ledger[0].ts_event.tolist() == [1, 2]
    assert ledger[0].net_returns.tolist() == [0.1, 0.2]
    assert timestamps.flags.writeable and returns.flags.writeable
    assert not ledger[0].net_returns.flags.writeable
    assert not ledger[0].ts_event.flags.writeable


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_invalid_returns_cannot_silently_become_performance(value: float) -> None:
    with pytest.raises(InvalidExprError, match="finite"):
        ReturnLedger.from_matrix(np.array([[value]]))
    frame = ReturnLedger.from_matrix(np.ones((2, 1))).to_polars()
    with pytest.raises(InvalidExprError, match="finite"):
        ReturnLedger.from_frame(frame.with_columns(pl.lit(value).alias("net_return")))


@pytest.mark.parametrize(
    "ts", [np.array([1, 1]), np.array([1, 2**63], dtype=np.uint64), np.array([1.5, 2.5])]
)
def test_ledger_rejects_ambiguous_timestamps(ts: np.ndarray) -> None:
    with pytest.raises(InvalidExprError, match="ts_event"):
        ReturnLedger.from_matrix(np.ones((2, 1)), ts_event=ts)
    frame = ReturnLedger.from_matrix(np.ones((2, 1))).to_polars()
    with pytest.raises(InvalidExprError, match="ts_event"):
        ReturnLedger.from_frame(frame.with_columns(pl.Series("ts_event", ts)))


def test_reordering_input_does_not_change_fingerprint() -> None:
    ts = np.array([1, 2, 3])
    data = np.arange(3.0)[:, None]
    ordered = ReturnLedger.from_matrix(data, ts_event=ts)
    reversed_rows = ReturnLedger.from_matrix(data[::-1], ts_event=ts[::-1])
    assert ordered[0].data_fingerprint == reversed_rows[0].data_fingerprint


def test_csv_preserves_numeric_text_metadata(tmp_path: Path) -> None:
    ledger = ReturnLedger.from_matrix(np.ones((2, 1)), strategy_name="001", code_version="0004")
    assert ReturnLedger.load(ledger.save(tmp_path / "history.csv")) == ledger


def test_archive_cannot_merge_different_candidates_into_one() -> None:
    first = ReturnLedger.from_matrix(np.ones((2, 1)), strategy_name="a").to_polars()
    second = ReturnLedger.from_matrix(
        np.ones((2, 1)), strategy_name="b", ts_event=np.array([1, 2])
    ).to_polars()
    with pytest.raises(InvalidExprError, match="run_order"):
        ReturnLedger.from_frame(pl.concat([first, second]))


def test_mixed_timeframes_keep_returns_near_minimum_epoch() -> None:
    ts = np.array([-(2**63), -(2**63) + 1])
    fine = ReturnLedger.from_matrix(np.array([[0.1], [0.2]]), timeframe="30m", ts_event=ts)
    coarse = ReturnLedger.from_matrix(np.array([[0.1]]), timeframe="1h", ts_event=ts[1:])
    common, data, _ = (fine + coarse).aligned_return_matrix()
    np.testing.assert_array_equal(common, ts[1:])
    np.testing.assert_allclose(data, [[0.32, 0.1]])


@pytest.mark.parametrize("column", ["code_version", "total_commissions", "periods_per_year"])
def test_archived_candidates_require_provenance_and_costs(column: str) -> None:
    frame = ReturnLedger.from_matrix(np.ones((2, 1))).to_polars()
    with pytest.raises(InvalidExprError, match=column):
        ReturnLedger.from_frame(frame.drop(column))


def test_unknown_candidate_source_cannot_be_relabeled_as_a_sweep() -> None:
    frame = ReturnLedger.from_matrix(np.ones((2, 1))).to_polars()
    with pytest.raises(InvalidExprError, match="source_kind"):
        ReturnLedger.from_frame(frame.with_columns(pl.lit("other").alias("source_kind")))
