from naughty.runner.data import _PreparedDataset
from naughty.runner.venues import resolve_venue_spec
from naughty.validation.runner import _slice_prepared_dataset


def test_fold_excludes_future_universe_changes_and_carries_active_membership():
    key = ("rank",)
    schedule = {10: frozenset({"A"}), 30: frozenset(), 40: frozenset({"B"})}
    dataset = _PreparedDataset(
        timeframe="1m",
        venue_spec=resolve_venue_spec("BINANCE_PERP"),
        instrument_id_strs={},
        price_precisions={},
        bars_by_symbol_tf={},
        stage1_universe_overrides={key: schedule},
    )

    fold = _slice_prepared_dataset(dataset, start_ts_ns=20, end_ts_ns=30)

    assert fold.stage1_universe_overrides[key] == {20: frozenset({"A"}), 30: frozenset()}
    assert dataset.stage1_universe_overrides[key][40] == frozenset({"B"})
