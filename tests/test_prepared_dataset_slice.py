"""Contract tests for ``_PreparedDataset.slice`` and the golden reconciliation of old slices."""

from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from naughty.expr import parse_timeframe_ns
from naughty.runner.data import BarArraySeries, _PreparedDataset, resample_closed_bars
from naughty.runner.venues import resolve_venue_spec

BASE_TF = "1m"


def _series(
    ts: list[int], *, aux: dict[str, list[float]] | None = None, offset: float = 0.0
) -> BarArraySeries:
    arr = np.arange(len(ts), dtype=np.float64) + offset
    return BarArraySeries(
        ts_event=np.asarray(ts, dtype=np.int64),
        open=arr + 1.0,
        high=arr + 2.0,
        low=arr + 0.5,
        close=arr + 1.5,
        volume=arr + 10.0,
        aux={k: np.asarray(v, dtype=np.float64) for k, v in (aux or {}).items()},
    )


def _tick(ts_event: int, ts_init: int) -> Any:
    return SimpleNamespace(ts_event=ts_event, ts_init=ts_init)


def _dataset() -> _PreparedDataset:
    return _PreparedDataset(
        timeframe=BASE_TF,
        venue_spec=resolve_venue_spec("BINANCE_PERP"),
        instrument_id_strs={"A": "A.BINANCE", "REF": "REF.BINANCE"},
        price_precisions={"A": 2, "REF": 2},
        bars_by_symbol_tf={
            "A": {
                BASE_TF: _series([0, 10, 20, 30, 40, 50], aux={"funding": [0, 1, 2, 3, 4, 5]}),
                "5m": _series([15, 45], aux={"oi": [99.0, 98.0]}, offset=100.0),
                "30s": _series([5, 15, 25], aux={"spread": [7.0, 8.0, 9.0]}),
            },
            "REF": {
                BASE_TF: _series([0, 20, 40], aux={"mark": [1.0, 2.0, 3.0]}),
            },
        },
        reference_symbols=frozenset({"REF"}),
        ticks_by_symbol={
            "A": [_tick(5, 25), _tick(15, 15), _tick(25, 35), _tick(35, 35)],
        },
        stage1_universe_overrides={
            ("rank",): {
                10: frozenset({"A"}),
                30: frozenset(),
                40: frozenset({"B"}),
                60: frozenset({"C"}),
            }
        },
    )


# ---------------------------------------------------------------------------
# Contract: bounds, aux, ticks, HTF, stage-1
# ---------------------------------------------------------------------------


def test_bounds_inclusive_vs_exclusive() -> None:
    ds = _dataset()
    inc = ds.bars_by_symbol_tf["A"][BASE_TF]
    assert ds.slice(10, 30).bars_by_symbol_tf["A"][BASE_TF].ts_event.tolist() == [
        10, 20, 30
    ]
    assert ds.slice(10, 30, bounds="exclusive").bars_by_symbol_tf["A"][
        BASE_TF
    ].ts_event.tolist() == [10, 20]
    assert ds.slice(10).bars_by_symbol_tf["A"][BASE_TF].ts_event.tolist() == [10, 20, 30, 40, 50]
    assert ds.slice(stop=30).bars_by_symbol_tf["A"][BASE_TF].ts_event.tolist() == [0, 10, 20, 30]
    assert ds.slice(stop=30, bounds="exclusive").bars_by_symbol_tf["A"][
        BASE_TF
    ].ts_event.tolist() == [0, 10, 20]
    # The source dataset is never mutated.
    assert inc.ts_event.tolist() == [0, 10, 20, 30, 40, 50]


def test_aux_streams_preserved_on_every_timeframe() -> None:
    sliced = _dataset().slice(10, 30)
    for tf_map in sliced.bars_by_symbol_tf.values():
        for series in tf_map.values():
            assert series.aux
            for arr in series.aux.values():
                assert arr.shape == series.ts_event.shape
    assert sliced.bars_by_symbol_tf["A"][BASE_TF].aux["funding"].tolist() == [1.0, 2.0, 3.0]
    assert sliced.bars_by_symbol_tf["REF"][BASE_TF].aux["mark"].tolist() == [2.0]


def test_empty_window_keeps_aux_keys() -> None:
    empty = _dataset().slice(100, 200).bars_by_symbol_tf["A"][BASE_TF]
    assert len(empty) == 0
    assert set(empty.aux) == {"funding"}
    assert empty.aux["funding"].shape == (0,)


def test_higher_timeframe_is_sliced_from_prepared_frames_not_resampled() -> None:
    ds = _dataset()
    sliced = ds.slice(0, 20)
    htf = sliced.bars_by_symbol_tf["A"]["5m"]
    assert htf.ts_event.tolist() == [15]
    # The prepared aux marker survives; resampling the base window would synthesize it.
    assert htf.aux["oi"].tolist() == [99.0]
    old_validation = resample_closed_bars(
        ds.slice(0, 20).bars_by_symbol_tf["A"][BASE_TF],
        base_timeframe=BASE_TF,
        target_timeframe="5m",
    )
    assert old_validation.ts_event.tolist() != htf.ts_event.tolist()


def test_lower_timeframe_sliced_normally() -> None:
    sliced = _dataset().slice(10, 20)
    assert sliced.bars_by_symbol_tf["A"]["30s"].ts_event.tolist() == [15]


def test_tick_policies_are_explicit() -> None:
    ds = _dataset()
    window = {"bounds": "inclusive"}
    by_event = ds.slice(10, 30, tick_policy="event_time", **window)
    by_max = ds.slice(10, 30, tick_policy="max_event_init", **window)
    dropped = ds.slice(10, 30, tick_policy="drop", **window)
    assert [t.ts_event for t in by_event.ticks_by_symbol["A"]] == [15, 25]
    # A tick whose ts_init lies beyond the window is excluded under the strict policy,
    # while a tick whose ts_event precedes it is admitted when ts_init is inside.
    assert [t.ts_event for t in by_max.ticks_by_symbol["A"]] == [5, 15]
    assert dropped.ticks_by_symbol == {}


def test_tick_policy_respects_exclusive_stop() -> None:
    ds = _dataset()
    assert [t.ts_event for t in ds.slice(10, 30, bounds="exclusive").ticks_by_symbol["A"]] == [
        5,
        15,
    ]


def test_stage1_override_carried_forward() -> None:
    key = ("rank",)
    ds = _dataset()
    inc = ds.slice(20, 50)
    assert inc.stage1_universe_overrides[key] == {
        20: frozenset({"A"}),
        30: frozenset(),
        40: frozenset({"B"}),
    }
    assert ds.slice(20, 30).stage1_universe_overrides[key] == {
        20: frozenset({"A"}),
        30: frozenset(),
    }
    assert ds.slice(20, 40, bounds="exclusive").stage1_universe_overrides[key] == {
        20: frozenset({"A"}),
        30: frozenset(),
    }


def test_invalid_arguments_rejected() -> None:
    ds = _dataset()
    for bad_bounds in ("half-open", ""):
        try:
            ds.slice(0, 10, bounds=bad_bounds)  # type: ignore[arg-type]
        except ValueError:
            pass
        else:  # pragma: no cover - contract guard
            raise AssertionError("bad bounds accepted")
    try:
        ds.slice(0, 10, tick_policy="keep")  # type: ignore[arg-type]
    except ValueError:
        pass
    else:  # pragma: no cover - contract guard
        raise AssertionError("bad tick policy accepted")


# ---------------------------------------------------------------------------
# Property: no future data, bounded length, aux shape
# ---------------------------------------------------------------------------


@given(
    ts=st.lists(st.integers(min_value=0, max_value=200), min_size=1, max_size=8, unique=True),
    start=st.integers(min_value=-10, max_value=210),
    stop=st.integers(min_value=-10, max_value=210),
    bounds=st.sampled_from(["inclusive", "exclusive"]),
)
@settings(max_examples=100, deadline=None)
def test_slice_never_leaks_future_rows(
    ts: list[int], start: int, stop: int, bounds: str
) -> None:
    ordered = sorted(ts)
    series = _series(ordered, aux={"x": [float(i) for i in range(len(ordered))]})
    ds = replace(_dataset(), bars_by_symbol_tf={"A": {BASE_TF: series}}, ticks_by_symbol={})
    sliced = ds.slice(start, stop, bounds=bounds).bars_by_symbol_tf["A"][BASE_TF]
    out = sliced.ts_event.tolist()
    if bounds == "inclusive":
        expected = [t for t in ordered if start <= t <= stop]
    else:
        expected = [t for t in ordered if start <= t < stop]
    assert out == expected
    assert len(sliced) == len(sliced.aux["x"])
    assert (not out) or (min(out) >= start and max(out) <= stop)


# ---------------------------------------------------------------------------
# Golden comparison: old validation / parity slices vs the shared operation
# ---------------------------------------------------------------------------


def _old_validation_slice(
    dataset: _PreparedDataset, start: int, end: int
) -> _PreparedDataset:
    """Verbatim pre-refactor validation semantics (inclusive, resampling HTF, event-time ticks)."""
    base_tf = dataset.timeframe
    base_tf_ns = parse_timeframe_ns(base_tf)

    def old_bars(series: BarArraySeries) -> BarArraySeries:
        lo = int(np.searchsorted(series.ts_event, start, side="left"))
        hi = int(np.searchsorted(series.ts_event, end, side="right"))
        return BarArraySeries(
            ts_event=np.ascontiguousarray(series.ts_event[lo:hi], dtype=np.int64),
            open=np.ascontiguousarray(series.open[lo:hi], dtype=np.float64),
            high=np.ascontiguousarray(series.high[lo:hi], dtype=np.float64),
            low=np.ascontiguousarray(series.low[lo:hi], dtype=np.float64),
            close=np.ascontiguousarray(series.close[lo:hi], dtype=np.float64),
            volume=np.ascontiguousarray(series.volume[lo:hi], dtype=np.float64),
            aux={
                k: np.ascontiguousarray(v[lo:hi], dtype=np.float64)
                for k, v in series.aux.items()
            },
        )

    new_bars = {}
    for sym, tf_map in dataset.bars_by_symbol_tf.items():
        if base_tf not in tf_map:
            new_bars[sym] = {tf: old_bars(s) for tf, s in tf_map.items()}
            continue
        sliced_base = old_bars(tf_map[base_tf])
        sym_tfs = {base_tf: sliced_base}
        for tf in sorted((k for k in tf_map if k != base_tf), key=parse_timeframe_ns):
            if parse_timeframe_ns(tf) >= base_tf_ns and len(sliced_base) > 0:
                sym_tfs[tf] = resample_closed_bars(
                    sliced_base, base_timeframe=base_tf, target_timeframe=tf
                )
            else:
                sym_tfs[tf] = old_bars(tf_map[tf])
        new_bars[sym] = sym_tfs
    new_ticks = {
        sym: [t for t in ticks if start <= int(t.ts_event) <= end]
        for sym, ticks in dataset.ticks_by_symbol.items()
    }
    overrides = {}
    for key, schedule in dataset.stage1_universe_overrides.items():
        active = max((ts for ts in schedule if ts <= start), default=None)
        changes = {ts: cohort for ts, cohort in schedule.items() if start < ts <= end}
        if active is not None and start <= end:
            changes[start] = schedule[active]
        overrides[key] = changes
    return replace(
        dataset,
        bars_by_symbol_tf=new_bars,
        ticks_by_symbol=new_ticks,
        stage1_universe_overrides=overrides,
    )


def _old_parity_slice(
    dataset: _PreparedDataset, ts_min: int | None, ts_max_exclusive: int | None
) -> _PreparedDataset:
    """Verbatim pre-refactor parity semantics (exclusive, always copies, drops all ticks)."""

    def old_bars(series: BarArraySeries) -> BarArraySeries:
        ts = series.ts_event
        lo = int(np.searchsorted(ts, int(ts_min), side="left")) if ts_min is not None else 0
        hi = (
            max(lo, int(np.searchsorted(ts, int(ts_max_exclusive), side="left")))
            if ts_max_exclusive is not None
            else int(ts.shape[0])
        )
        sl = slice(lo, hi)
        return BarArraySeries(
            ts_event=np.ascontiguousarray(ts[sl], dtype=np.int64),
            open=np.ascontiguousarray(series.open[sl], dtype=np.float64),
            high=np.ascontiguousarray(series.high[sl], dtype=np.float64),
            low=np.ascontiguousarray(series.low[sl], dtype=np.float64),
            close=np.ascontiguousarray(series.close[sl], dtype=np.float64),
            volume=np.ascontiguousarray(series.volume[sl], dtype=np.float64),
            aux={k: np.ascontiguousarray(a[sl], dtype=np.float64) for k, a in series.aux.items()},
        )

    return replace(
        dataset,
        bars_by_symbol_tf={
            sym: {tf: old_bars(s) for tf, s in tf_map.items()}
            for sym, tf_map in dataset.bars_by_symbol_tf.items()
        },
        ticks_by_symbol={},
    )


def _assert_bars_equal(left: _PreparedDataset, right: _PreparedDataset) -> None:
    assert left.bars_by_symbol_tf.keys() == right.bars_by_symbol_tf.keys()
    for sym, tf_map in left.bars_by_symbol_tf.items():
        assert tf_map.keys() == right.bars_by_symbol_tf[sym].keys()
        for tf, series in tf_map.items():
            other = right.bars_by_symbol_tf[sym][tf]
            assert np.array_equal(series.ts_event, other.ts_event)
            for col in ("open", "high", "low", "close", "volume"):
                assert np.array_equal(getattr(series, col), getattr(other, col))
            assert series.aux.keys() == other.aux.keys()
            for key in series.aux:
                assert np.array_equal(series.aux[key], other.aux[key])


def test_golden_validation_semantics_for_base_and_lower_timeframes() -> None:
    ds = _dataset()
    for start, end in ((0, 25), (10, 30), (15, 45)):
        old = _old_validation_slice(ds, start, end)
        new = ds.slice(start, end)
        # Base and lower timeframes are unchanged by the reconciliation.
        for tf in (BASE_TF, "30s"):
            for sym in ds.bars_by_symbol_tf:
                if tf not in ds.bars_by_symbol_tf[sym]:
                    continue
                assert np.array_equal(
                    old.bars_by_symbol_tf[sym][tf].ts_event,
                    new.bars_by_symbol_tf[sym][tf].ts_event,
                )
        # Stage-1 carry-forward is unchanged.
        assert old.stage1_universe_overrides == new.stage1_universe_overrides


def test_golden_intentional_differences_enumerated() -> None:
    ds = _dataset()
    old = _old_validation_slice(ds, 10, 30)
    new = ds.slice(10, 30)

    # (1) HTF bars are now sliced from prepared frames instead of resampled from base.
    old_htf = old.bars_by_symbol_tf["A"]["5m"]
    new_htf = new.bars_by_symbol_tf["A"]["5m"]
    assert old_htf.ts_event.tolist() != new_htf.ts_event.tolist()
    assert new_htf.ts_event.tolist() == [15]
    assert new_htf.aux["oi"].tolist() == [99.0]

    # (2) Ticks now use max(ts_event, ts_init) by default: a tick initialized past the
    # window is no longer admitted merely because its event time is inside it.
    old_ticks = [t.ts_event for t in old.ticks_by_symbol["A"]]
    new_ticks = [t.ts_event for t in new.ticks_by_symbol["A"]]
    assert old_ticks == [15, 25]
    assert new_ticks == [5, 15]
    assert 25 not in new_ticks  # ts_event inside the window but ts_init=35 beyond it
    assert 5 in new_ticks  # ts_event before the window but ts_init=25 inside it


def test_golden_parity_bars_identical_and_ticks_deliberately_kept() -> None:
    ds = _dataset()
    for ts_min, ts_max in ((None, 20), (15, 45), (10, None)):
        old = _old_parity_slice(ds, ts_min, ts_max)
        new = ds.slice(ts_min, ts_max, bounds="exclusive")
        _assert_bars_equal(old, new)
        # Deliberate change: ticks are filtered by policy instead of silently dropped.
        assert old.ticks_by_symbol == {}
        expected = [
            t
            for t in ds.ticks_by_symbol["A"]
            if ts_min is None or max(t.ts_event, t.ts_init) >= ts_min
        ]
        if ts_max is not None:
            expected = [t for t in expected if max(t.ts_event, t.ts_init) < ts_max]
        assert [t.ts_event for t in new.ticks_by_symbol["A"]] == [t.ts_event for t in expected]
        # Deliberate change: stage-1 schedules are windowed, not copied whole.
        assert old.stage1_universe_overrides == ds.stage1_universe_overrides
        for key, schedule in ds.stage1_universe_overrides.items():
            expected_schedule = {
                ts: cohort
                for ts, cohort in schedule.items()
                if (ts_max is None or ts < ts_max) and (ts_min is None or ts > ts_min)
            }
            if ts_min is not None:
                active = max((ts for ts in schedule if ts <= ts_min), default=None)
                if active is not None:
                    expected_schedule[ts_min] = schedule[active]
            assert new.stage1_universe_overrides[key] == expected_schedule
